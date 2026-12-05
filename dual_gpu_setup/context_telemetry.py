"""Privacy-preserving context profiles from inference usage and optional tokenizer probes."""
from __future__ import annotations

import hashlib
import json
import queue
import sqlite3
import threading
import time
from collections import Counter, OrderedDict, defaultdict
from contextlib import closing
from pathlib import Path
from urllib.request import Request, urlopen


SOURCE_NAMES = {"system", "user", "assistant", "tool_responses", "tool_definitions", "mcp_tools",
                "skills", "memory", "repository", "retrieval", "compacted_history", "prior_reasoning"}
ROLE_SOURCES = {"system": "system", "developer": "system", "user": "user",
                "assistant": "assistant", "tool": "tool_responses", "function": "tool_responses"}


def token_count(value):
    return value if type(value) is int and value >= 0 else None


def context_budget(capacity, input_tokens, cached_tokens, reserve, thresholds):
    """Account for cached tokens as a subset of logical input and reserve separately."""
    capacity = token_count(capacity) or None
    occupied = token_count(input_tokens)
    reserve = token_count(reserve)
    cached = token_count(cached_tokens)
    cached = min(cached, occupied) if cached is not None and occupied is not None else None
    remaining = capacity - occupied if capacity is not None and occupied is not None else None
    utilization = round(100 * occupied / capacity, 2) if remaining is not None else None
    pressure = max((limit for limit in thresholds if utilization is not None and utilization >= limit), default=None)
    return {"capacity_tokens": capacity, "input_tokens": occupied, "cached_tokens": cached,
            "reserve_tokens": reserve, "free_tokens": max(0, remaining) if remaining is not None else None,
            "free_after_reserve": max(0, remaining - reserve) if remaining is not None and reserve is not None else None,
            "reserve_shortfall": max(0, reserve - remaining) if remaining is not None and reserve is not None else None,
            "utilization_pct": utilization, "pressure_threshold": pressure}


def _request_json(base_url, path, data=None):
    body = json.dumps(data, ensure_ascii=False).encode() if data is not None else None
    request = Request(base_url + path, data=body, headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=0.6) as response:
        return json.loads(response.read(4 * 1024**2))


class LlamaContextAdapter:
    def __init__(self):
        self.cache = OrderedDict()

    @staticmethod
    def available(process):
        worker = getattr(process, "proc", None)
        return worker is not None and worker.poll() is None

    def count(self, process, text):
        if not self.available(process):
            return None
        key = (process.base_url, process.pid, hashlib.sha256(text.encode()).digest())
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        result = _request_json(process.base_url, "/tokenize", {"content": text, "add_special": False, "parse_special": True})
        tokens = result.get("tokens")
        if isinstance(tokens, list):
            self.cache[key] = len(tokens)
            if len(self.cache) > 128:
                self.cache.popitem(last=False)
            return len(tokens)
        return None

    def slots(self, process):
        if not self.available(process):
            return []
        try:
            response = _request_json(process.base_url, "/slots")
            if not isinstance(response, list):
                return []
            return [
                {"id": slot["id"], "capacity_tokens": token_count(slot.get("n_ctx")),
                 "processing": slot.get("is_processing"),
                 "tokens": token_count(slot.get("n_prompt_tokens")),
                 "kv_used_tokens": token_count(slot.get("n_past")),
                 "kv_cache_bytes": token_count(slot.get("kv_cache_bytes"))}
                for slot in response if isinstance(slot, dict) and type(slot.get("id")) is int
            ]
        except (OSError, ValueError, TypeError):
            return []


def _parts(payload, metadata):
    groups = defaultdict(list)
    provenance = {}
    multimodal = False
    sources = metadata.get("message_sources")
    sources = sources if isinstance(sources, dict) else {}
    for index, message in enumerate(payload.get("messages") or []):
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        explicit = sources.get(str(index))
        tagged = isinstance(explicit, str) and explicit in SOURCE_NAMES
        name = explicit if tagged else ROLE_SOURCES.get(role if isinstance(role, str) else "")
        if name is None:
            continue
        content = message.get("content")
        if isinstance(content, str):
            groups[name].append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    groups[name].append(item["text"])
                else:
                    multimodal = True
        if message.get("tool_calls"):
            groups[name].append(json.dumps(message["tool_calls"], ensure_ascii=False))
        source = "attributed" if tagged else "estimated"
        provenance[name] = source if name not in provenance or provenance[name] == source else "estimated"
    tools = payload.get("tools")
    if isinstance(tools, list):
        mcp_indices = metadata.get("mcp_tool_indices")
        mcp = {index for index in mcp_indices if type(index) is int} if isinstance(mcp_indices, list) else set()
        for index, tool in enumerate(tools):
            name = "mcp_tools" if index in mcp else "tool_definitions"
            groups[name].append(json.dumps(tool, ensure_ascii=False))
            provenance[name] = "attributed" if index in mcp else "estimated"
    for field in ("prompt", "input_prefix", "input_suffix", "input_extra"):
        part = payload.get(field)
        if isinstance(part, str):
            groups["user"].append(part)
            provenance["user"] = "estimated"
    return groups, provenance, multimodal


def _profile_categories(adapter, process, payload, metadata, total):
    groups, provenance, multimodal = _parts(payload, metadata)
    categories = []
    max_chars = 256_000
    tokenization_available = True
    for name, values in groups.items():
        chars = sum(map(len, values))
        if not chars:
            continue
        count = None
        if tokenization_available and 0 < chars <= max_chars:
            try:
                count = adapter.count(process, "\n".join(values))
            except (OSError, ValueError, AttributeError):
                tokenization_available = False
        # Character estimates for very large or unsupported payloads would obscure the residual.
        categories.append({"category": name, "tokens": count, "source": provenance[name] if count is not None else "unavailable"})
    if multimodal:
        categories.append({"category": "multimodal", "tokens": None, "source": "unavailable"})
    known = sum(item["tokens"] or 0 for item in categories)
    if total is not None and known > total:
        # Separately tokenized text can exceed the rendered prompt (e.g. template truncation).
        for item in categories:
            if item["tokens"] is not None:
                item["tokens"] = item["tokens"] * total // known
                item["source"] = "estimated"
        known = sum(item["tokens"] or 0 for item in categories)
    template = None
    if total is not None and not multimodal and not payload.get("tools") and categories and all(
            item["tokens"] is not None for item in categories):
        messages = payload.get("messages") or []
        if (messages and all(isinstance(m, dict) and isinstance(m.get("content"), str)
                             and isinstance(m.get("role"), str) and m["role"] in ROLE_SOURCES
                             and not m.get("tool_calls") for m in messages)
                and sum(len(m["content"]) for m in messages) <= max_chars and adapter.available(process)):
            try:
                template_request = {key: payload[key] for key in ("messages", "chat_template_kwargs") if key in payload}
                rendered = _request_json(process.base_url, "/apply-template", template_request).get("prompt")
                if isinstance(rendered, str):
                    rendered_count = adapter.count(process, rendered)
                    if rendered_count is not None and abs(rendered_count - total) <= 1:
                        template = min(total - known, max(0, rendered_count - known))
            except (OSError, ValueError, AttributeError):
                pass
    if template is not None:
        categories.append({"category": "chat_template", "tokens": template, "source": "estimated"})
    if total is not None:
        categories.append({"category": "unattributed", "tokens": total - known - (template or 0), "source": "reconciled"})
    duplicates = sum(count - 1 for count in Counter(
        hashlib.sha256(part.encode()).digest() for parts in groups.values() for part in parts
        if len(part) >= 1024
    ).values() if count > 1)
    return categories, duplicates


def _recommendations(budget, categories, duplicates, resources):
    notes = []
    if budget["pressure_threshold"] is not None:
        notes.append("Prepare to compact the session before the context window fills.")
    if budget["reserve_shortfall"]:
        notes.append("Reduce prompt size or allocate a larger context to fit the requested output.")
    total = budget["input_tokens"]
    counts = {item["category"]: item["tokens"] or 0 for item in categories}
    if total and counts.get("tool_responses", 0) > total * 0.35:
        notes.append("Tool responses dominate this request. Consider limiting or summarizing long results.")
    if total and counts.get("retrieval", 0) > total * 0.35:
        notes.append("Retrieved documents dominate this request. Consider retrieving fewer chunks.")
    if total and counts.get("system", 0) + counts.get("skills", 0) > total * 0.35:
        notes.append("Instructions account for over 35% of this request. Check for overlapping instructions.")
    if total and counts.get("tool_definitions", 0) + counts.get("mcp_tools", 0) > total * 0.35:
        notes.append("Tool schemas account for over 35% of this request. Consider loading tools on demand.")
    if duplicates:
        notes.append("This request repeats long text. Check repeated files or tool results.")
    if resources.get("spill_suspected"):
        notes.append("Shared GPU memory suggests possible VRAM pressure. Check context length and KV cache placement.")
    return notes


class ContextTelemetry:
    """One bounded background writer, with token-count-only persistence and time-based retention."""

    def __init__(self, path: Path, *, enabled: bool, thresholds, retention_days: int):
        self.path = path
        self.enabled = enabled
        self.thresholds = tuple(thresholds)
        self.retention_days = retention_days
        self.adapter = LlamaContextAdapter()
        self.pending = queue.Queue(maxsize=8)
        self.closed = threading.Event()
        self.lock = threading.Lock()
        self.thread = None
        self.dropped = 0
        self.errors = 0

    def enqueue(self, identity, process, payload, metadata, result):
        if not self.enabled or self.closed.is_set():
            return
        statistics = {key: result.get(key) or {} for key in ("usage", "timing", "resources")}
        try:
            self.pending.put_nowait((identity, process, payload, metadata if isinstance(metadata, dict) else {}, statistics))
        except queue.Full:
            self.dropped += 1
            return
        if self.thread is None:
            with self.lock:
                if self.thread is None:
                    self.thread = threading.Thread(target=self._write, name="context-telemetry", daemon=True)
                    self.thread.start()

    def close(self):
        self.closed.set()
        if self.thread:
            self.thread.join(3)

    def _write(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=2)) as db:
                db.execute("PRAGMA journal_mode = WAL")
                db.execute("""CREATE TABLE IF NOT EXISTS samples (
                    run_id TEXT PRIMARY KEY, created REAL NOT NULL, project_id TEXT, session_id TEXT,
                    origin_os TEXT, instance_id TEXT, context_json TEXT NOT NULL)""")
                db.execute("CREATE INDEX IF NOT EXISTS context_created ON samples(created DESC)")
                db.execute("CREATE INDEX IF NOT EXISTS context_session ON samples(session_id, created DESC)")
                db.commit()
                last_prune = 0
                while not self.closed.is_set() or not self.pending.empty():
                    try:
                        job = self.pending.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    try:
                        record = self._build(*job)
                        now = time.time()
                        with db:
                            db.execute("INSERT OR REPLACE INTO samples VALUES (?, ?, ?, ?, ?, ?, ?)",
                                       (record["run_id"], now, record["project_id"], record["session_id"],
                                        record["origin_os"], record["instance_id"], json.dumps(record)))
                            if now - last_prune >= 3600:
                                db.execute("DELETE FROM samples WHERE created < ?", (now - self.retention_days * 86400,))
                                last_prune = now
                    except (OSError, sqlite3.Error, TypeError, ValueError, AttributeError, KeyError):
                        self.errors += 1
                    finally:
                        self.pending.task_done()
        except (OSError, sqlite3.Error):
            self.errors += 1
        finally:
            with self.lock:
                self.thread = None

    def _build(self, identity, process, payload, metadata, statistics):
        usage, timing, resources = (statistics[key] for key in ("usage", "timing", "resources"))
        total = token_count(usage.get("input_tokens"))
        slot_id = token_count(identity.get("slot_id"))
        slots = [] if self.closed.is_set() else self.adapter.slots(process)
        inferred_slot = next((s for s in slots if s["id"] == slot_id), None)
        if inferred_slot is None and len(slots) == 1:
            inferred_slot = slots[0]
        limits = {s["capacity_tokens"] for s in slots if s["capacity_tokens"]}
        slot_capacity = inferred_slot["capacity_tokens"] if inferred_slot else (next(iter(limits)) if len(limits) == 1 else None)
        capacity = slot_capacity or identity["configured_context"]
        reserve = payload.get("max_completion_tokens", payload.get("max_tokens", payload.get("n_predict")))
        budget = context_budget(capacity, total, usage.get("cached_input_tokens"), reserve, self.thresholds)
        if self.closed.is_set():
            categories = [{"category": "unattributed", "tokens": total, "source": "reconciled"}] if total is not None else []
            duplicates = 0
        else:
            categories, duplicates = _profile_categories(self.adapter, process, payload, metadata, total)
        generated = token_count(usage.get("output_tokens"))
        notes = _recommendations(budget, categories, duplicates, resources)
        cached = budget["cached_tokens"]
        if metadata.get("expect_prefix_reuse") is True and total and total >= 1024 and cached is not None and cached / total < 0.2:
            notes.append("Less than 20% of the expected reusable prefix was cached. Check changes to the leading messages and tools.")
        return {**identity, **budget, "slot_id": inferred_slot["id"] if inferred_slot else slot_id,
                "capacity_source": "runtime_slot" if slot_capacity else "configured_instance",
                "input_source": "measured" if total is not None else "unavailable",
                "kv_used_tokens": inferred_slot.get("kv_used_tokens") if inferred_slot else None,
                "kv_cache_bytes": inferred_slot.get("kv_cache_bytes") if inferred_slot else None,
                "cache_hit_pct": round(cached / total * 100, 2) if total and cached is not None else None,
                "categories": categories, "duplicate_parts": duplicates,
                "deferred_tool_tokens": token_count(metadata.get("deferred_tool_tokens")),
                "compaction_reported": metadata.get("compacted") is True,
                "output_tokens": generated, "reasoning_tokens": token_count(usage.get("thinking_tokens")),
                "timing": {key: timing.get(key) for key in ("time_to_first_token_ms", "prefill_tokens_per_second",
                            "tokens_per_second", "end_to_end_duration_ms", "draft_acceptance_rate")},
                "resources": {key: resources.get(key) for key in ("peak_dedicated_vram_bytes", "peak_shared_gpu_memory_bytes",
                              "avg_gpu_utilization_pct", "spill_suspected")},
                "recommendations": notes}

    def query(self, *, limit=120, run_id=None, project_id=None, session_id=None, origin_os=None):
        conditions = ["created >= ?"]
        values = [time.time() - self.retention_days * 86400]
        for column, value in (("run_id", run_id), ("project_id", project_id), ("session_id", session_id), ("origin_os", origin_os)):
            if value:
                conditions.append(f"{column} = ?")
                values.append(value)
        if not self.path.is_file():
            return []
        try:
            with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
                rows = db.execute(f"SELECT context_json FROM samples WHERE {' AND '.join(conditions)} "
                                  "ORDER BY created DESC LIMIT ?", (*values, max(1, min(500, limit)))).fetchall()
                return [json.loads(row[0]) for row in rows]
        except (sqlite3.Error, OSError):
            return []
