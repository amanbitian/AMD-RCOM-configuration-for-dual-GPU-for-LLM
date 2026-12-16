"""The only way the coding agent touches the disk: confined to one folder, backed up before every change.

Nothing here deletes data for good. A file is copied into the session's backup folder (outside the project) and the
change is journalled *before* the file is touched, so a crash half-way through still leaves a way back. `undo` only
reverts a file that is still exactly as the agent left it; anything edited since is reported and left alone.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import uuid
from pathlib import Path
from typing import Any, Callable

MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_LIST_ENTRIES = 400
MAX_SEARCH_HITS = 100
MAX_COMMAND_OUTPUT = 16_000
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".pytest_cache", ".mypy_cache", ".next", "dist",
             "build", "target"}
MAX_SNAPSHOT = 20_000
MAX_OUTLINE_NAMES = 25
# top-level definitions (and Python methods): Python, JavaScript/TypeScript, Go and Rust
_DEFINITION = re.compile(
    r"^(?: {4})?((?:async def|def) \w+\([^\n]{0,100}?\)|class \w+)|"
    r"^(?:export (?:default )?)?((?:async )?function \w+\([^\n]{0,80}?\)|(?:interface|class|type|enum) \w+)|"
    r"^export (const \w+)|^(func [^\n{]{1,100})|^(?:pub )?((?:fn|struct|trait) \w+)", re.MULTILINE)
_WINDOWS_RESERVED = re.compile(r"^(con|prn|aux|nul|com[0-9]|lpt[0-9])(\..*)?$", re.IGNORECASE)


class WorkspaceError(Exception):
    """A refused or failed file operation; the message is written for the model and the user."""


def _is_within(path: Path, parent: Path) -> bool:
    return path == parent or parent in path.parents


def _system_folders() -> list[Path]:
    if os.name == "nt":
        names = ("SystemRoot", "ProgramFiles", "ProgramFiles(x86)", "ProgramW6432", "ProgramData")
        return [Path(os.environ[name]) for name in names if os.environ.get(name)]
    return [Path(p) for p in ("/bin", "/boot", "/dev", "/etc", "/proc", "/sbin", "/sys", "/usr")]


def open_project_folder(raw: str, create: bool, protected: tuple[Path, ...] = (),
                        private: tuple[Path, ...] = ()) -> Path:
    """Validate (and optionally create) the folder a session may work in.

    `protected`: folders that must not be inside the project folder (the agent could then change them).
    `private`: folders the project must neither contain nor sit inside (the service's own data and code)."""
    if not isinstance(raw, str) or not raw.strip():
        raise WorkspaceError("Enter a project folder.")
    expanded = Path(os.path.expandvars(raw.strip().strip('"'))).expanduser()
    if not expanded.is_absolute():
        raise WorkspaceError("The project folder must be a full path, for example F:/Projects/my-app.")
    root = expanded.resolve()
    home = Path.home().resolve()
    if root.parent == root:
        raise WorkspaceError("A whole drive cannot be a project folder. Choose a folder inside it.")
    if _is_within(home, root):
        raise WorkspaceError("Your home folder (or a folder above it) is too broad. Choose a project folder.")
    if any(part.lower() in {".git", ".ssh"} for part in root.parts):
        raise WorkspaceError("A .git or .ssh folder cannot be a project folder.")
    for folder in _system_folders():
        if _is_within(root, folder.resolve()):
            raise WorkspaceError(f"{root} is a system folder.")
    for folder in private:
        folder = folder.resolve()
        if _is_within(root, folder) or _is_within(folder, root):
            raise WorkspaceError(f"{root} overlaps the Studio's own files ({folder}). Choose a separate folder.")
    for folder in protected:
        if _is_within(folder.resolve(), root):
            raise WorkspaceError(f"{root} contains {folder}, which the agent must not change. Choose a separate folder.")
    if root.exists() and not root.is_dir():
        raise WorkspaceError(f"{root} is a file, not a folder.")
    if not root.exists():
        if not create:
            raise WorkspaceError(f"{root} does not exist. Tick 'Create the folder' to make it.")
        try:
            root.mkdir(parents=True)
        except OSError as exc:
            raise WorkspaceError(f"Could not create {root}: {exc}") from exc
    return root


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def syntax_check(path: Path) -> str | None:
    """Parse, never execute. None: no checker for this file. "": it parses. Otherwise the problem."""
    suffix = path.suffix.lower()
    try:
        if suffix == ".py":
            compile(path.read_bytes(), str(path.name), "exec", dont_inherit=True)
        elif suffix == ".json":
            json.loads(path.read_text(encoding="utf-8-sig"))
        elif suffix == ".toml":
            tomllib.loads(path.read_text(encoding="utf-8-sig"))
        elif suffix in {".js", ".mjs", ".cjs"} and shutil.which("node"):
            done = subprocess.run([shutil.which("node"), "--check", str(path)], capture_output=True, text=True,
                                  timeout=30, stdin=subprocess.DEVNULL)
            if done.returncode:
                detail = done.stderr.strip()
                if suffix == ".js" and re.search(r"outside a module|Unexpected token 'export'", detail):
                    return None  # an ES module without "type": "module"; node cannot judge it
                return detail[:1500]
        else:
            return None
    except SyntaxError as exc:
        return f"line {exc.lineno}: {exc.msg}"
    except (ValueError, RecursionError, MemoryError) as exc:
        return str(exc)[:1500] or type(exc).__name__
    except (OSError, subprocess.SubprocessError):
        return None
    return ""


def kill_tree(process: subprocess.Popen) -> None:
    """Stop one command we started, with its children."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True, check=False)
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def run_command(command: str, cwd: Path, timeout: float, cancel: threading.Event, network: dict[str, str] | None = None,
                started: Callable[[int], None] = lambda pid: None) -> tuple[int | None, str, str]:
    """Run an approved command. `network`: settings for its internet connections; `started` gets its process id. Returns (exit code, output tail, "" | "timeout" | "cancelled")."""
    options: dict[str, Any] = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
        if sys.platform == "win32" else {"start_new_session": True}
    )
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8", "CI": "1", **(network or {})}
    stopped = ""
    with tempfile.TemporaryFile() as output:  # a file, not a pipe: a chatty command cannot block itself
        process = subprocess.Popen(command, shell=True, cwd=cwd, stdin=subprocess.DEVNULL, stdout=output,
                                   stderr=subprocess.STDOUT, env=environment, **options)
        started(process.pid)
        deadline = time.monotonic() + timeout
        while process.poll() is None:
            if cancel.is_set() or time.monotonic() > deadline:
                stopped = "cancelled" if cancel.is_set() else "timeout"
                kill_tree(process)
                break
            cancel.wait(0.1)
        try:
            process.wait(10)
        except subprocess.TimeoutExpired:
            process.kill()
        size = output.seek(0, os.SEEK_END)
        output.seek(max(0, size - MAX_COMMAND_OUTPUT))
        text = output.read().decode("utf-8", errors="replace")
    if size > MAX_COMMAND_OUTPUT:
        text = f"[... {size - MAX_COMMAND_OUTPUT} earlier bytes omitted ...]\n{text}"
    return process.returncode, text, stopped


class Workspace:
    def __init__(self, root: Path, backups: Path, journal: Callable[[dict], None]):
        """`journal(change)` must persist the change record; it is called before the file is touched."""
        self.root = root.resolve()
        self.backups = backups
        self._journal = journal
        self._seen: dict[str, str] = {}  # file -> hash of the full content the model has been shown or wrote
        self._paged: dict[str, tuple[str, int]] = {}  # file -> (hash, last line shown) while it is read page by page
        self.read_limit = 40_000

    # ------------------------------------------------------------- paths
    def resolve(self, relative: Any, write: bool = False) -> Path:
        if not isinstance(relative, str) or not relative.strip():
            raise WorkspaceError("path is required.")
        candidate = Path(relative.strip())
        if not candidate.is_absolute():
            candidate = self.root / candidate
        try:
            resolved = candidate.resolve()
        except (OSError, ValueError) as exc:
            raise WorkspaceError(f"Invalid path {relative!r}: {exc}") from exc
        if not _is_within(resolved, self.root):
            raise WorkspaceError(f"{relative} is outside the project folder. Use paths inside it.")
        parts = resolved.relative_to(self.root).parts
        if os.name == "nt" and any(":" in p or p.endswith((".", " ")) or _WINDOWS_RESERVED.match(p) for p in parts):
            raise WorkspaceError(f"{relative} is not a valid Windows file name.")
        if write:
            if not parts:
                raise WorkspaceError("The project folder itself cannot be overwritten.")
            if any(p.lower() == ".git" for p in parts):
                raise WorkspaceError("The .git folder is read-only for the agent.")
        return resolved

    def relative(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix() or "."

    def _walk(self, start: Path):
        isjunction = getattr(os.path, "isjunction", lambda _p: False)
        for folder, directories, files in os.walk(start, followlinks=False):
            directories[:] = sorted(d for d in directories
                                    if d not in SKIP_DIRS and not isjunction(os.path.join(folder, d)))
            yield Path(folder), directories, sorted(files)

    # ------------------------------------------------------------- reading
    def list_files(self, path: str = ".") -> str:
        start = self.resolve(path or ".")
        if not start.is_dir():
            raise WorkspaceError(f"{path} is not a folder.")
        entries: list[str] = []
        for folder, directories, files in self._walk(start):
            entries.extend(f"{self.relative(folder / d)}/" for d in directories)
            for name in files:
                try:
                    entries.append(f"{self.relative(folder / name)} ({(folder / name).stat().st_size} bytes)")
                except OSError:
                    continue
            if len(entries) > MAX_LIST_ENTRIES:
                return "\n".join(entries[:MAX_LIST_ENTRIES]) + "\n[... more entries; list a sub-folder ...]"
        return "\n".join(entries) or "(the folder is empty)"

    def _bytes(self, path: Path) -> bytes:
        if path.stat().st_size > MAX_FILE_BYTES:
            raise WorkspaceError(f"{self.relative(path)} is larger than {MAX_FILE_BYTES // 1024 // 1024} MB.")
        return path.read_bytes()

    def _text(self, path: Path) -> tuple[str, bytes]:
        data = self._bytes(path)
        if b"\x00" in data[:8192]:
            raise WorkspaceError(f"{self.relative(path)} is a binary file.")
        try:
            return data.decode("utf-8-sig"), data
        except UnicodeDecodeError as exc:
            raise WorkspaceError(f"{self.relative(path)} is not UTF-8 text; the agent will not change it.") from exc

    def read_file(self, path: str, offset: int = 1, limit: int | None = None) -> str:
        target = self.resolve(path)
        if not target.is_file():
            raise WorkspaceError(f"{path} does not exist.")
        text, data = self._text(target)
        lines = text.replace("\r\n", "\n").split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        first = max(1, int(offset or 1))
        chosen = lines[first - 1:first - 1 + int(limit)] if limit else lines[first - 1:]
        shown: list[str] = []
        used = 0
        for line in chosen:
            if used + len(line) + 1 > self.read_limit and shown:
                break
            shown.append(line[:self.read_limit])
            used += len(line) + 1
        last = first + len(shown) - 1
        body = "\n".join(shown)
        if first == 1 and last >= len(lines) and used <= self.read_limit:
            self._seen[str(target)] = sha256(data)
            return body if body else "(the file is empty)"
        digest = sha256(data)
        known, covered = self._paged.get(str(target), ("", 0))
        covered = covered if known == digest else 0
        if first <= covered + 1:
            self._paged[str(target)] = (digest, max(covered, last))
            if max(covered, last) >= len(lines):
                self._seen[str(target)] = digest  # every page has been shown, so it may be replaced
        if last >= len(lines):
            return f"{body}\n[lines {first}-{last} of {len(lines)}; this is the end of the file]"
        return f"{body}\n[lines {first}-{last} of {len(lines)}; call read_file with offset={last + 1} for more]"

    def search(self, pattern: str, path: str = ".", glob: str = "") -> str:
        if not isinstance(pattern, str) or not pattern:
            raise WorkspaceError("pattern is required.")
        try:
            expression = re.compile(pattern)
        except re.error:
            expression = re.compile(re.escape(pattern))
        start = self.resolve(path or ".")
        hits: list[str] = []
        files = [start] if start.is_file() else (folder / n for folder, _d, names in self._walk(start) for n in names)
        for file in files:
            if glob and not fnmatch.fnmatch(file.name, glob):
                continue
            try:
                text, _ = self._text(self.resolve(str(file)))
            except (WorkspaceError, OSError):
                continue
            for number, line in enumerate(text.splitlines(), 1):
                if expression.search(line[:2000]):
                    hits.append(f"{self.relative(file)}:{number}: {line.strip()[:200]}")
                    if len(hits) >= MAX_SEARCH_HITS:
                        return "\n".join(hits) + "\n[... more matches ...]"
        return "\n".join(hits) or "(no matches)"

    # ------------------------------------------------------------- what changed, and what is in it
    def fingerprint(self) -> dict[str, tuple[int, int]] | None:
        """Size and time of every file, to notice what a command changed. None for a very large folder."""
        found: dict[str, tuple[int, int]] = {}
        for folder, _directories, files in self._walk(self.root):
            for name in files:
                try:
                    stat = (folder / name).stat()
                except OSError:
                    continue
                found[self.relative(folder / name)] = (stat.st_size, stat.st_mtime_ns)
                if len(found) > MAX_SNAPSHOT:
                    return None
        return found

    def outline(self, name: str) -> str:
        """One line per file: its length and the names it defines, so the model need not re-read it to recall them."""
        try:
            path = self.resolve(name)
            if not path.is_file():
                return f"{name} (deleted)"
            text, _data = self._text(path)
        except (WorkspaceError, OSError):
            return name
        names = [next(filter(None, match.groups())).strip() for match in _DEFINITION.finditer(text)]
        shown = "; ".join(names[:MAX_OUTLINE_NAMES]) + (f"; +{len(names) - MAX_OUTLINE_NAMES} more"
                                                        if len(names) > MAX_OUTLINE_NAMES else "")
        return f"{name} ({len(text.splitlines())} lines)" + (f": {shown}" if shown else "")

    # ------------------------------------------------------------- writing
    def _backup(self, data: bytes, name: str) -> str:
        self.backups.mkdir(parents=True, exist_ok=True)
        target = self.backups / f"{time.time_ns()}-{uuid.uuid4().hex[:6]}-{name[-80:]}"
        with open(target, "xb") as handle:  # never overwrites an earlier backup
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        return str(target)

    @staticmethod
    def _atomic_write(path: Path, data: bytes) -> None:
        temporary = path.with_name(f".dgpu-{uuid.uuid4().hex[:12]}.tmp")
        try:
            with open(temporary, "xb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            if path.exists():
                shutil.copymode(path, temporary)
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()  # our own half-written copy; the original was never touched

    def _make_parents(self, folder: Path) -> None:
        missing = []
        while not folder.exists():
            missing.append(folder)
            folder = folder.parent
        for new in reversed(missing):
            self._journal({"op": "mkdir", "path": self.relative(new), "backup": None, "before_sha": None, "after_sha": None})
            new.mkdir()

    def make_directory(self, path: str) -> str:
        target = self.resolve(path, write=True)
        if target.is_dir():
            return f"{self.relative(target)}/ already exists."
        if target.exists():
            raise WorkspaceError(f"{path} is a file.")
        try:
            self._make_parents(target)
        except OSError as exc:
            raise WorkspaceError(f"Could not create {path}: {exc}") from exc
        return f"Created folder {self.relative(target)}/"

    def _commit(self, target: Path, data: bytes) -> str:
        if len(data) > MAX_FILE_BYTES:
            raise WorkspaceError(f"Files over {MAX_FILE_BYTES // 1024 // 1024} MB are not written.")
        try:
            self._make_parents(target.parent)
            before = self._bytes(target) if target.exists() else None
            if before == data:
                self._seen[str(target)] = sha256(data)
                return f"{self.relative(target)} already has exactly this content."
            self._journal({
                "op": "create" if before is None else "modify", "path": self.relative(target),
                "backup": None if before is None else self._backup(before, target.name),
                "before_sha": None if before is None else sha256(before), "after_sha": sha256(data),
            })
            self._atomic_write(target, data)
        except OSError as exc:
            raise WorkspaceError(f"Could not write {self.relative(target)}: {exc}") from exc
        self._seen[str(target)] = sha256(data)
        verb = "Created" if before is None else "Updated"
        result = f"{verb} {self.relative(target)} ({len(data)} bytes)."
        problem = syntax_check(target)
        if problem:
            result += f"\nSYNTAX ERROR in the file you just wrote, fix it:\n{problem}"
        return result

    @staticmethod
    def _encode(text: str, before: bytes | None) -> bytes:
        """Keep an existing file's line endings and byte-order mark."""
        text = text.replace("\r\n", "\n")
        if before is not None and b"\r\n" in before:
            text = text.replace("\n", "\r\n")
        data = text.encode("utf-8")
        if before is not None and before.startswith(b"\xef\xbb\xbf"):
            data = b"\xef\xbb\xbf" + data
        return data

    def write_file(self, path: str, content: str) -> str:
        if not isinstance(content, str):
            raise WorkspaceError("content must be a string.")
        target = self.resolve(path, write=True)
        if target.is_dir():
            raise WorkspaceError(f"{path} is a folder.")
        before = None
        if target.exists():
            _text, before = self._text(target)
            if self._seen.get(str(target)) != sha256(before):
                raise WorkspaceError(f"{path} already exists and you have not read its current content. "
                                     "Call read_file on the whole file first, so nothing is overwritten by accident.")
        return self._commit(target, self._encode(content, before))

    # ------------------------------------------------------------- another program's changes
    def text_of(self, target: Path) -> str:
        return self._text(target)[0]

    def replace_file(self, path: str, content: str) -> None:
        """Write a file for a harness, which keeps track itself of what it has read."""
        if not isinstance(content, str):
            raise WorkspaceError("content must be a string.")
        target = self.resolve(path, write=True)
        if target.is_dir():
            raise WorkspaceError(f"{path} is a folder.")
        before = self._text(target)[1] if target.exists() else None
        self._commit(target, self._encode(content, before))

    def watch(self, path: str) -> Callable[[], None]:
        """For a harness that writes a file by itself: back it up now. Call the result once it has been written."""
        target = self.resolve(path, write=True)
        if target.is_dir():
            raise WorkspaceError(f"{path} is a folder.")
        before = self._bytes(target) if target.exists() else None
        backup = None if before is None else self._backup(before, target.name)
        missing = [folder for folder in target.parents if self.root in folder.parents and not folder.exists()]

        def written() -> None:
            after = target.read_bytes() if target.is_file() else None
            if after == before:
                return
            for folder in reversed(missing):
                if folder.is_dir():
                    self._journal({"op": "mkdir", "path": self.relative(folder), "backup": None, "before_sha": None,
                                   "after_sha": None})
            self._journal({"op": "create" if before is None else "delete" if after is None else "modify",
                           "path": self.relative(target), "backup": backup,
                           "before_sha": None if before is None else sha256(before),
                           "after_sha": None if after is None else sha256(after)})

        return written

    def edit_file(self, path: str, old_string: str, new_string: str, replace_all: bool = False) -> str:
        target = self.resolve(path, write=True)
        if not target.is_file():
            raise WorkspaceError(f"{path} does not exist; use write_file to create it.")
        if not isinstance(old_string, str) or not old_string or not isinstance(new_string, str):
            raise WorkspaceError("old_string (non-empty) and new_string are required.")
        text, before = self._text(target)
        text = text.replace("\r\n", "\n")
        old_string = old_string.replace("\r\n", "\n")
        count = text.count(old_string)
        if count == 0:
            raise WorkspaceError("old_string was not found. Read the file and copy the text exactly.")
        if count > 1 and not replace_all:
            raise WorkspaceError(f"old_string appears {count} times; include more context or set replace_all.")
        updated = text.replace(old_string, new_string.replace("\r\n", "\n"), -1 if replace_all else 1)
        return self._commit(target, self._encode(updated, before))

    def delete_file(self, path: str) -> str:
        target = self.resolve(path, write=True)
        if not target.is_file():
            raise WorkspaceError(f"{path} is not a file. Folders are never deleted by the agent.")
        try:
            before = self._bytes(target)
            self._journal({"op": "delete", "path": self.relative(target), "backup": self._backup(before, target.name),
                           "before_sha": sha256(before), "after_sha": None})
            target.unlink()
        except OSError as exc:
            raise WorkspaceError(f"Could not delete {path}: {exc}") from exc
        return f"Deleted {self.relative(target)} (a backup is kept; Undo restores it)."

    # ------------------------------------------------------------- undo
    def undo(self, change: dict) -> str:
        """Revert one journalled change. Returns "undone" or the reason it was left alone."""
        target = self.resolve(change["path"], write=True)
        op = change["op"]
        if op == "mkdir":
            if not target.exists():
                return "undone"
            try:
                target.rmdir()  # only removes an empty folder
            except OSError:
                return "folder is not empty; kept"
            return "undone"
        current = sha256(target.read_bytes()) if target.is_file() else None
        if current == change["before_sha"]:
            return "undone"  # already in the earlier state (or the write never happened)
        if current != change["after_sha"]:
            return "changed since the agent wrote it; left as it is"
        if op == "create":
            self._backup(target.read_bytes(), target.name)
            target.unlink()
            return "undone"
        saved = Path(change["backup"] or "")
        if not saved.is_file() or sha256(saved.read_bytes()) != change["before_sha"]:
            return "backup is missing or damaged; left as it is"
        target.parent.mkdir(parents=True, exist_ok=True)
        self._atomic_write(target, saved.read_bytes())
        return "undone"
