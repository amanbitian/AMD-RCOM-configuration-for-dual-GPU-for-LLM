"""Persistent, opt-in execution of bundled Studio skills against local models."""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import threading
import time
import uuid
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Callable

from dual_gpu_setup import threejs_asset

LOGGER = logging.getLogger(__name__)
HARNESS = "studio"
ACTIVE = ("running", "cancel_requested")
SKILLS = {threejs_asset.SKILL_ID: threejs_asset}


class JobError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def harnesses(enabled: bool) -> list[dict]:
    return [
        {"id": HARNESS, "name": "Studio", "managed_execution": enabled,
         "external_connection": False, "skills": list(SKILLS), "local_only": True},
        {"id": "cline", "name": "Cline", "managed_execution": False, "external_connection": True},
        {"id": "opencode", "name": "OpenCode", "managed_execution": False, "external_connection": True},
    ]


def skills() -> list[dict]:
    return [skill.metadata() for skill in SKILLS.values()]


def required_text(payload: dict, key: str, limit: int) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= limit:
        raise JobError(f"{key} must be a string of 1 to {limit} characters.")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise JobError(f"{key} must contain valid Unicode text.") from exc
    return value.strip()


def target_config(payload: dict) -> dict:
    target = {"model": required_text(payload, "model", 300), "lane": required_text(payload, "lane", 80)}
    if "context_window" in payload:
        context = payload["context_window"]
        if type(context) is not int or context <= 0:
            raise JobError("context_window must be a positive integer.")
        target["context_window"] = context
    if "reasoning_effort" in payload:
        target["reasoning_effort"] = required_text(payload, "reasoning_effort", 32)
    return target


def job_request(payload: dict) -> dict:
    skill_id = required_text(payload, "skill", 100)
    skill = SKILLS.get(skill_id)
    if skill is None:
        raise JobError(f"Unknown skill {skill_id!r}. Available skills: {', '.join(SKILLS)}.")
    allowed = {"harness", "skill", "task", "model", "lane", "reviewer", "context_window", "reasoning_effort",
               "project_id", "local_only", "max_runtime_minutes", "idempotency_key"}
    unknown = sorted(set(payload) - allowed - skill.REQUEST_FIELDS)
    if unknown:
        raise JobError(f"Unsupported job fields: {', '.join(map(repr, unknown))}.")
    harness = payload.get("harness", HARNESS)
    if harness != HARNESS:
        raise JobError(f"Harness {harness!r} is unavailable for managed execution. Select 'studio'.")
    if payload.get("local_only", True) is not True:
        raise JobError("The Studio harness requires local_only=true.")
    runtime = payload.get("max_runtime_minutes", 5)
    if type(runtime) is not int or not 1 <= runtime <= 15:
        raise JobError("max_runtime_minutes must be an integer from 1 to 15.")

    request = {"harness": HARNESS, "skill": skill_id, "skill_version": skill.SKILL_VERSION,
               "task": required_text(payload, "task", 6000), **target_config(payload),
               "local_only": True, "max_runtime_minutes": runtime}
    if "reviewer" in payload:
        reviewer = payload["reviewer"]
        if not isinstance(reviewer, dict) or set(reviewer) - {"model", "lane", "context_window", "reasoning_effort"}:
            raise JobError("reviewer accepts model, lane, context_window, and reasoning_effort.")
        request["reviewer"] = target_config(reviewer)
        if request["reviewer"]["lane"] == request["lane"]:
            raise JobError("Select a different GPU lane for the reviewer or omit reviewer.")
    try:
        request.update(skill.request_options(payload))
    except ValueError as exc:
        raise JobError(str(exc)) from exc
    if "project_id" in payload:
        request["project_id"] = required_text(payload, "project_id", 200)
    if "idempotency_key" in payload:
        request["idempotency_key"] = required_text(payload, "idempotency_key", 200)
    return request


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class AgentJobs:
    def __init__(self, path: Path, preflight: Callable, complete: Callable):
        self.path = path
        self._preflight = preflight
        self._complete = complete
        self._lock = threading.Lock()
        self._active: dict[str, threading.Thread] = {}
        self._closed = False
        with self._db() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, request TEXT NOT NULL, status TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
                idempotency_key TEXT UNIQUE, result TEXT, error TEXT
            )""")
            db.execute("UPDATE jobs SET status = 'interrupted', updated_at = ?, error = ? "
                       "WHERE status IN (?, ?)", (now(), "Studio stopped before the job finished.", *ACTIVE))

    @contextmanager
    def _db(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            db.row_factory = sqlite3.Row
            yield db

    @staticmethod
    def _present(row: sqlite3.Row) -> dict:
        result = json.loads(row["result"]) if row["result"] else None
        if result is not None and result.pop("module", None) is not None:
            result["artifact_url"] = f"/api/agent-jobs/{row['id']}/artifact"
        return {"id": row["id"], "request": json.loads(row["request"]), "status": row["status"],
                "created_at": row["created_at"], "updated_at": row["updated_at"],
                "result": result, "error": row["error"]}

    def _get(self, job_id: str) -> sqlite3.Row:
        if not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise JobError("Agent job not found.", 404)
        with self._db() as db:
            row = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise JobError("Agent job not found.", 404)
        return row

    def get(self, job_id: str) -> dict:
        return self._present(self._get(job_id))

    def recent(self) -> list[dict]:
        with self._db() as db:
            rows = db.execute("SELECT * FROM jobs ORDER BY created_at DESC LIMIT 20").fetchall()
        return [self._present(row) for row in rows]

    def artifact(self, job_id: str) -> str:
        row = self._get(job_id)
        result = json.loads(row["result"]) if row["result"] else {}
        if "module" not in result:
            raise JobError("This job has no validated asset.", 404)
        return result["module"]

    def submit(self, payload: dict) -> dict:
        request = self.normalize_request(payload)
        encoded = json.dumps(request, sort_keys=True, allow_nan=False)
        key = request.get("idempotency_key")
        with self._lock:
            if self._closed:
                raise JobError("Studio is shutting down.", 503)
            if key:
                with self._db() as db:
                    existing = db.execute("SELECT * FROM jobs WHERE idempotency_key = ?", (key,)).fetchone()
                if existing is not None:
                    saved = json.loads(existing["request"])
                    saved["skill_version"] = request["skill_version"]
                    if saved != request:
                        raise JobError("This idempotency_key already belongs to a different request.", 409)
                    return self._present(existing)
            if len(self._active) >= 2:
                raise JobError("Two managed jobs are already running. Retry when one finishes.", 503)
            self._preflight(request)
            job_id = uuid.uuid4().hex
            timestamp = now()
            with self._db() as db:
                db.execute("INSERT INTO jobs (id, request, status, created_at, updated_at, idempotency_key) "
                           "VALUES (?, ?, 'running', ?, ?, ?)", (job_id, encoded, timestamp, timestamp, key))
            worker = threading.Thread(target=self._run, args=(job_id, request), name=f"agent-job-{job_id[:8]}", daemon=True)
            self._active[job_id] = worker
            try:
                worker.start()
            except RuntimeError:
                self._active.pop(job_id)
                self._finish(job_id, "failed", "Studio could not start the job worker.")
            return self.get(job_id)

    def normalize_request(self, payload: dict) -> dict:
        return job_request(payload)

    def cancel(self, job_id: str) -> dict:
        self._get(job_id)
        with self._db() as db:
            db.execute("UPDATE jobs SET status = 'cancel_requested', updated_at = ? "
                       "WHERE id = ? AND status = 'running'", (now(), job_id))
        return self.get(job_id)

    def stop(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            with self._db() as db:
                db.execute("UPDATE jobs SET status = 'cancel_requested', updated_at = ? "
                           "WHERE status = 'running'", (now(),))

    def _finish(self, job_id: str, status: str, error: str | None = None) -> None:
        with self._db() as db:
            db.execute("""UPDATE jobs SET status = CASE WHEN status = 'cancel_requested' THEN 'cancelled' ELSE ? END,
                       updated_at = ?, error = CASE WHEN status = 'cancel_requested' THEN NULL ELSE ? END
                       WHERE id = ? AND status IN (?, ?)""", (status, now(), error, job_id, *ACTIVE))

    def _save(self, job_id: str, result: dict) -> None:
        with self._db() as db:
            db.execute("UPDATE jobs SET result = ?, updated_at = ? WHERE id = ? AND status IN (?, ?)",
                       (json.dumps(result, allow_nan=False), now(), job_id, *ACTIVE))

    def _stage(self, job_id: str, deadline: float, target: dict, messages: list[dict], max_tokens: int) -> tuple[str, dict]:
        if self._get(job_id)["status"] != "running":
            raise JobError("Job cancelled.")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise JobError("Job reached its runtime limit.")
        text, metrics = self._complete(target, messages, remaining, max_tokens)
        if time.monotonic() > deadline:
            raise JobError("Job reached its runtime limit.")
        return text, metrics

    def _run(self, job_id: str, request: dict) -> None:
        started = time.monotonic()
        deadline = started + request["max_runtime_minutes"] * 60
        result: dict[str, Any] = {}
        try:
            SKILLS[request["skill"]].execute(request, partial(self._stage, job_id, deadline),
                                            partial(self._save, job_id), result)
            self._finish_after_save(job_id, result, started, "completed")
        except (JobError, ValueError) as exc:
            self._finish_after_save(job_id, result, started, "failed", str(exc))
        except Exception:
            LOGGER.exception("Managed agent job %s failed", job_id)
            self._finish_after_save(job_id, result, started, "failed", "Job execution failed. See the service log.")
        finally:
            with self._lock:
                self._active.pop(job_id, None)

    def _finish_after_save(self, job_id: str, result: dict, started: float, status: str, error: str | None = None) -> None:
        result["elapsed_seconds"] = round(time.monotonic() - started, 3)
        self._save(job_id, result)
        self._finish(job_id, status, error)
