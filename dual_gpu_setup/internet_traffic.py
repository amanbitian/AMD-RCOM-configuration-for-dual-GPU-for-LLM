"""Where models, and the programs they run, connect to on the internet. With history.

Two ways of seeing it, because neither sees everything:

* A proxy on this computer. Commands the coding agent runs, and other harnesses, are told to use it. It sees each
  connection exactly: the site, the time and how much was sent and received. HTTPS stays encrypted, so it cannot see
  pages or what was sent.
* A watcher that lists the open connections of model servers, LM Studio, Studio and everything they started. It catches
  programs that ignore the proxy, but not their amounts, and it can miss a connection that lasts less than a second.

Nothing here connects anywhere by itself: countries come from a file on this computer, if there is one.
"""
from __future__ import annotations

import base64
import bisect
import csv
import hmac
import ipaddress
import logging
import os
import secrets
import select
import socket
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

try:
    import psutil
except ImportError:  # pragma: no cover - then there is only the proxy
    psutil = None

LOGGER = logging.getLogger(__name__)

AGENT, SERVER, LMSTUDIO, STUDIO = "Coding agent", "Model server", "LM Studio", "Studio"
SOURCES = (AGENT, SERVER, LMSTUDIO, STUDIO)
IDLE_SECONDS = 600.0  # a tunnel with nothing in it for this long is closed
BUSY_POLL, QUIET_POLL = 1.0, 5.0
LOCATIONS = "ip-country.csv"  # start,end,country code: for example DB-IP's free "IP to Country Lite"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _address(ip: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        found = ipaddress.ip_address(ip.split("%")[0])
    except ValueError:
        return None
    return getattr(found, "ipv4_mapped", None) or found


def is_loopback(host: str) -> bool:
    address = _address(host)
    return host.lower() == "localhost" or bool(address and (address.is_loopback or address.is_unspecified))


class Locations:
    """Countries of IP addresses, from a file. Reads nothing until it is asked, and again when the file changes."""

    def __init__(self, path: Path):
        self.path = path
        self._stamp: float | None = None
        self._ranges: dict[int, tuple[list[int], list[int], list[str]]] = {}
        self._lock = threading.Lock()

    def _load(self) -> None:
        try:
            stamp = self.path.stat().st_mtime
        except OSError:
            self._stamp, self._ranges = None, {}
            return
        if stamp == self._stamp:
            return
        rows: dict[int, list[tuple[int, int, str]]] = {4: [], 6: []}
        with self.path.open(newline="", encoding="utf-8") as file:
            for row in csv.reader(file):
                try:
                    start, end = ipaddress.ip_address(row[0]), ipaddress.ip_address(row[1])
                    rows[start.version].append((int(start), int(end), row[2]))
                except (IndexError, ValueError):
                    continue  # a heading
        self._ranges = {v: tuple(map(list, zip(*sorted(found)))) for v, found in rows.items() if found}  # type: ignore[misc]
        self._stamp = stamp

    def known(self) -> bool:
        return self.path.is_file()

    def country(self, ip: str) -> str:
        """A country code, "local" for an address that is not on the internet, or ""."""
        address = _address(ip)
        if address is None:
            return ""
        if not address.is_global:
            return "local"
        with self._lock:
            self._load()
            starts, ends, names = self._ranges.get(address.version, ([], [], []))
        at = bisect.bisect_right(starts, int(address)) - 1
        return names[at] if at >= 0 and int(address) <= ends[at] else ""


class Traffic:
    """The history, the proxy and the watcher."""

    def __init__(self, data_dir: Path, servers: Callable[[], Iterable[int]] = lambda: ()):
        """`servers` gives the process ids of the model servers."""
        self.path = data_dir / "internet_traffic.sqlite3"
        self.locations = Locations(data_dir / LOCATIONS)
        self._servers = servers
        self._lock = threading.Lock()
        self._tickets: dict[str, dict] = {}  # proxy user -> who it is
        self._pids: dict[int, dict] = {}  # processes the coding agent started -> who they work for
        self._ours: set[int] = set()  # local ports of the proxy's own connections
        self._open: dict[tuple, int] = {}  # connection seen by the watcher -> its row
        self._stop = threading.Event()
        self._proxy: ThreadingHTTPServer | None = None
        self._watching = False
        data_dir.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode = WAL").fetchone()
        self._db.execute("PRAGMA synchronous = NORMAL")
        with self._write() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS connections (
                id INTEGER PRIMARY KEY AUTOINCREMENT, started TEXT NOT NULL, ended TEXT, source TEXT NOT NULL,
                session_id TEXT, title TEXT, program TEXT, command TEXT, host TEXT NOT NULL, ip TEXT, port INTEGER,
                secure INTEGER, url TEXT, sent INTEGER, received INTEGER, seen_by TEXT NOT NULL, error TEXT)""")
            db.execute("CREATE INDEX IF NOT EXISTS idx_connections ON connections(started)")
            db.execute("UPDATE connections SET ended = started WHERE ended IS NULL")  # Studio stopped meanwhile

    # ------------------------------------------------------------- history
    @contextmanager
    def _write(self):
        with self._lock, self._db:
            yield self._db

    def _begin(self, who: dict, host: str, port: int, seen_by: str, **more) -> int:
        values = {"started": now(), "source": who["source"], "session_id": who.get("session_id"),
                  "title": who.get("title"), "program": who.get("program"), "command": who.get("command"),
                  "host": host, "port": port, "seen_by": seen_by, **more}
        with self._write() as db:
            return db.execute(f"INSERT INTO connections ({', '.join(values)}) VALUES ({', '.join('?' * len(values))})",
                              list(values.values())).lastrowid

    def _update(self, row: int, **values) -> None:
        with self._write() as db:
            db.execute(f"UPDATE connections SET {', '.join(f'{k} = ?' for k in values)} WHERE id = ?",
                       [*values.values(), row])

    def history(self, *, since: str = "", search: str = "", source: str = "", before: int = 0, limit: int = 200) -> dict:
        where, values = ["1 = 1"], []
        if since:
            where.append("started >= ?")
            values.append(since)
        if source:
            where.append("source = ?")
            values.append(source)
        if search:
            like = "%" + search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            fields = ("host", "ip", "program", "command", "title", "url")
            where.append("(" + " OR ".join(f"{field} LIKE ? ESCAPE '\\'" for field in fields) + ")")
            values += [like] * len(fields)
        chosen = " AND ".join(where)
        page = chosen + (" AND id < ?" if before else "")
        with self._lock:
            rows = self._db.execute(f"SELECT * FROM connections WHERE {page} ORDER BY id DESC LIMIT ?",
                                    [*values, *([before] if before else []), limit + 1]).fetchall()
            hosts = self._db.execute(
                f"SELECT host, MAX(ip) ip, COUNT(*) connections, SUM(sent) sent, SUM(received) received, "
                f"MAX(started) last FROM connections WHERE {chosen} GROUP BY host ORDER BY last DESC", values).fetchall()
        return {
            "connections": [{**dict(r), "location": self.locations.country(r["ip"] or "")} for r in rows[:limit]],
            "more": len(rows) > limit,
            "hosts": [{**dict(r), "location": self.locations.country(r["ip"] or "")} for r in hosts[:200]],
            "totals": {"connections": sum(r["connections"] for r in hosts), "hosts": len(hosts),
                       "sent": sum(r["sent"] or 0 for r in hosts), "received": sum(r["received"] or 0 for r in hosts)},
            "sources": list(SOURCES),
            "monitor": {"proxy": self._proxy is not None, "watcher": self._watching,
                        "locations": self.locations.known(),
                        "own_proxy": self._their_proxy()},
        }

    # ------------------------------------------------------------- for the coding agent
    @staticmethod
    def _their_proxy() -> bool:
        """The user already needs a proxy to reach the internet: leave it alone."""
        return any(os.environ.get(name) for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                                                     "http_proxy", "https_proxy", "all_proxy"))

    @contextmanager
    def follow(self, session_id: str, title: str, command: str = "", program: str = ""):
        """Yields (environment for a process, function to call with its process id) for as long as it runs."""
        who = {"source": AGENT, "session_id": session_id, "title": title[:200], "command": command[:500],
               "program": program}
        ticket, pids = secrets.token_hex(8), []
        with self._lock:
            self._tickets[ticket] = who

        def started(pid: int) -> None:
            with self._lock:
                self._pids[pid] = who
            pids.append(pid)

        try:
            yield self._environment(ticket), started
        finally:
            with self._lock:
                self._tickets.pop(ticket, None)
                for pid in pids:
                    self._pids.pop(pid, None)

    def _environment(self, ticket: str) -> dict[str, str]:
        if self._proxy is None or self._their_proxy():
            return {}
        url = f"http://{ticket}:{self._key}@127.0.0.1:{self._proxy.server_address[1]}"
        here = ",".join(filter(None, (os.environ.get("NO_PROXY") or os.environ.get("no_proxy"),
                                      "127.0.0.1,localhost,::1")))
        found = {"HTTP_PROXY": url, "HTTPS_PROXY": url, "NO_PROXY": here, "NODE_USE_ENV_PROXY": "1"}
        if os.name != "nt":  # names differ by case only there
            found |= {"http_proxy": url, "https_proxy": url, "no_proxy": here}
        return found

    # ------------------------------------------------------------- running
    def start(self) -> None:
        self._key = secrets.token_hex(16)
        try:
            proxy = _Proxy(("127.0.0.1", 0), _Handler)
        except OSError as exc:
            LOGGER.warning("Internet traffic proxy could not start: %s", exc)
        else:
            proxy.traffic, self._proxy = self, proxy
            threading.Thread(target=proxy.serve_forever, name="traffic-proxy", daemon=True).start()
        if psutil is not None:
            self._watching = True
            threading.Thread(target=self._watch, name="traffic-watch", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        if self._proxy is not None:
            self._proxy.shutdown()
            self._proxy.server_close()
            self._proxy = None

    def close(self) -> None:
        self.stop()
        with self._lock:
            self._db.close()

    # ------------------------------------------------------------- the proxy
    def _who(self, header: str) -> dict | None:
        try:
            kind, _, coded = header.partition(" ")
            ticket, _, key = base64.b64decode(coded, validate=True).decode("ascii").partition(":")
        except (ValueError, UnicodeDecodeError):
            return None
        if kind.lower() != "basic" or not hmac.compare_digest(key, self._key):
            return None
        with self._lock:
            return self._tickets.get(ticket)

    # ------------------------------------------------------------- the watcher
    def _watch(self) -> None:
        while True:
            with self._lock:
                busy = bool(self._tickets)
            if self._stop.wait(BUSY_POLL if busy else QUIET_POLL):
                return
            try:
                self.look()
            except Exception as exc:  # noqa: BLE001 - a process that ended meanwhile, or a locked database
                if not self._stop.is_set():
                    LOGGER.debug("Could not read the open connections: %s", exc)

    def look(self) -> None:
        """Record the connections open now."""
        everything = psutil.net_connections(kind="inet")
        listening = {(c.pid, c.laddr.port) for c in everything if c.status == psutil.CONN_LISTEN}
        outgoing = [c for c in everything if c.raddr and c.pid and not is_loopback(c.raddr.ip)
                    and (c.pid, c.laddr.port) not in listening]
        parents: dict[int, tuple[int, str]] = {}
        for pid in {c.pid for c in outgoing}:
            self._trace(pid, parents)
        with self._lock:
            agents, ours = dict(self._pids), set(self._ours)
        servers = set(self._servers())
        found: dict[tuple, tuple[dict, str]] = {}
        for c in outgoing:
            if c.pid == os.getpid() and (c.laddr.port in ours or c.status == "SYN_SENT"):
                continue  # the proxy's own, recorded there (or about to be)
            who = self._owner(c.pid, parents, agents, servers)
            if who is not None:
                found[(c.pid, c.laddr.port, c.raddr.ip, c.raddr.port)] = (who, parents.get(c.pid, (0, ""))[1])
        for key in [key for key in self._open if key not in found]:
            self._update(self._open.pop(key), ended=now())
        fresh = [key for key in found if key not in self._open]
        for key in fresh:
            who, program = found[key]
            _pid, _port, ip, port = key
            self._open[key] = self._begin({**who, "program": program}, ip, port, "watcher", ip=ip,
                                          secure=1 if port == 443 else None)

    @staticmethod
    def _trace(pid: int, parents: dict[int, tuple[int, str]]) -> None:
        """Note the parents of a process, up to the first one."""
        while pid and pid not in parents and len(parents) < 5000:
            try:
                process = psutil.Process(pid)
                parents[pid] = (process.ppid(), process.name())
            except psutil.Error:
                parents[pid] = (0, "")
            pid = parents[pid][0]

    @staticmethod
    def _owner(pid: int, parents: dict[int, tuple[int, str]], agents: dict[int, dict], servers: set[int]) -> dict | None:
        me, seen = os.getpid(), set()
        while pid and pid not in seen:
            seen.add(pid)
            name = parents.get(pid, (0, ""))[1].lower()
            if pid in agents:
                return agents[pid]
            if pid in servers or name.startswith("llama-server"):
                return {"source": SERVER}
            if name.startswith(("lm studio", "lm-studio", "lmstudio", "lms.", "llmster")) or name == "lms":
                return {"source": LMSTUDIO}
            if pid == me:
                return {"source": STUDIO}
            pid = parents.get(pid, (0, ""))[0]
        return None


class _Proxy(ThreadingHTTPServer):
    daemon_threads = True
    traffic: Traffic

    def handle_error(self, request, client_address) -> None:
        LOGGER.debug("Traffic proxy connection failed", exc_info=True)


class _Handler(BaseHTTPRequestHandler):
    """One connection through the proxy."""
    rbufsize = 0  # what follows the request's head belongs to the other side: leave it in the socket
    timeout = 60

    def log_message(self, *_args) -> None:
        pass

    def _refuse(self, status: int, text: str) -> None:
        body = text.encode()
        self.send_response(status)
        if status == 407:
            self.send_header("Proxy-Authenticate", 'Basic realm="Dual GPU Studio"')
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _forward(self) -> None:
        self.close_connection = True
        traffic: Traffic = self.server.traffic
        who = traffic._who(self.headers.get("Proxy-Authorization") or "")
        if who is None:
            return self._refuse(407, "This proxy belongs to Dual GPU Studio.")
        tunnel = self.command == "CONNECT"
        try:
            target = urlsplit(f"//{self.path}" if tunnel else self.path)
            host, port = target.hostname, target.port or (443 if tunnel else 80)
        except ValueError:
            host = None
        if not host or (not tunnel and target.scheme != "http"):
            return self._refuse(400, "Not a proxy request.")
        row = None
        if not is_loopback(host):
            # no query and no password: the history is not the place for them
            url = None if tunnel else f"{self.command} http://{target.netloc.rpartition('@')[2]}{target.path or '/'}"
            row = traffic._begin(who, host, port, "proxy", secure=int(tunnel), url=url)
        try:
            other = socket.create_connection((host, port), timeout=30)
        except OSError as exc:
            if row:
                traffic._update(row, ended=now(), sent=0, received=0, error=str(exc)[:300])
            return self._refuse(502, f"Could not connect to {host}: {exc}")
        local = other.getsockname()[1]
        with traffic._lock:
            traffic._ours.add(local)
        counts = [0, 0]
        try:
            if row:
                traffic._update(row, ip=other.getpeername()[0])
            if tunnel:
                self.send_response_only(200, "Connection established")
                self.end_headers()
            else:
                path = (target.path or "/") + (f"?{target.query}" if target.query else "")
                skip = ("proxy-authorization", "proxy-connection", "connection")
                lines = [f"{self.command} {path} HTTP/1.1",
                         *(f"{k}: {v}" for k, v in self.headers.items() if k.lower() not in skip), "Connection: close"]
                head = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")
                other.sendall(head)
                counts[0] = len(head)
            self._relay(other, counts, (lambda: traffic._update(row, sent=counts[0], received=counts[1])) if row else None)
        finally:
            other.close()
            with traffic._lock:
                traffic._ours.discard(local)
            if row:
                try:
                    traffic._update(row, ended=now(), sent=counts[0], received=counts[1])
                except sqlite3.ProgrammingError:
                    pass  # Studio is closing

    def _relay(self, other: socket.socket, counts: list[int], report: Callable[[], None] | None) -> None:
        here = self.connection
        here.settimeout(60)
        other.settimeout(60)
        reading, quiet, told = {here: (other, 0), other: (here, 1)}, time.monotonic(), time.monotonic()
        while reading:
            ready, _, _ = select.select(list(reading), [], [], 1.0)
            if ready:
                quiet = time.monotonic()
            elif time.monotonic() - quiet > IDLE_SECONDS or self.server.traffic._stop.is_set():
                return
            if report and time.monotonic() - told > 2:
                told = time.monotonic()
                report()
            for side in ready:
                to, at = reading[side]
                try:
                    data = side.recv(65536)
                    if data:
                        to.sendall(data)
                        counts[at] += len(data)
                        continue
                    to.shutdown(socket.SHUT_WR)
                except OSError:
                    return
                del reading[side]

    do_CONNECT = do_GET = do_POST = do_HEAD = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _forward
