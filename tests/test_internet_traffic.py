"""Internet traffic: the proxy, the watcher, the history and who may read it. Nothing here leaves this computer."""
from __future__ import annotations

import os
import socket
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request, urlopen

import pytest

from dual_gpu_setup import internet_traffic as net
from dual_gpu_setup.coding_workspace import run_command


@pytest.fixture
def traffic(tmp_path, monkeypatch):
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(net, "psutil", None)  # the watcher must not look at the real computer
    found = net.Traffic(tmp_path)
    found.start()
    yield found
    found.close()


@pytest.fixture
def site():
    """Answers "pong:" and what it was sent."""
    server = socket.create_server(("127.0.0.1", 0))

    def serve():
        while True:
            try:
                client, _ = server.accept()
            except OSError:
                return
            with client:
                data = client.recv(65536)
                client.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\npong" if b"HTTP/1.1\r\n" in data else b"pong:" + data)

    threading.Thread(target=serve, daemon=True).start()
    yield server.getsockname()[1]
    server.close()


@pytest.fixture
def example(monkeypatch, site):
    """example.test is the pretend site."""
    real = socket.create_connection
    monkeypatch.setattr(net.socket, "create_connection",
                        lambda to, **k: real(("127.0.0.1", site) if to[0] == "example.test" else to, **k))


def settled(traffic, **query):
    for _ in range(100):
        data = traffic.history(**query)
        if data["connections"] and all(c["ended"] for c in data["connections"]):
            return data
        time.sleep(0.05)
    pytest.fail(str(traffic.history()))


def connect(url, head):
    at = net.urlsplit(url)
    sock = socket.create_connection((at.hostname, at.port), timeout=10)
    sock.sendall(head)
    return sock


def test_a_tunnel_is_measured_and_attributed(traffic, example):
    import base64
    with traffic.follow("s1", "My task", command="pip install x") as (env, _):
        at = net.urlsplit(env["HTTPS_PROXY"])
        login = base64.b64encode(f"{at.username}:{at.password}".encode()).decode()
        sock = connect(env["HTTPS_PROXY"], f"CONNECT example.test:443 HTTP/1.1\r\nProxy-Authorization: Basic {login}\r\n\r\n".encode())
        assert b" 200 " in sock.recv(1000)
        sock.sendall(b"hello")
        assert sock.recv(1000) == b"pong:hello"
        sock.close()
        data = settled(traffic)
    row = data["connections"][0]
    assert (row["host"], row["port"], row["sent"], row["received"]) == ("example.test", 443, 5, 10)
    assert (row["source"], row["session_id"], row["title"], row["command"]) == ("Coding agent", "s1", "My task", "pip install x")
    assert row["url"] is None and row["secure"] == 1 and data["totals"]["hosts"] == 1


def test_a_plain_page_is_fetched_by_a_real_command_and_its_query_is_not_kept(traffic, example, tmp_path):
    script = tmp_path / "get.py"
    script.write_text("import urllib.request as u; print(u.urlopen('http://example.test/a?token=secret').read().decode())")
    with traffic.follow("s1", "t", command="get") as (env, started):
        code, output, _ = run_command(f'"{sys.executable}" "{script}"', tmp_path, 60, threading.Event(), env, started)
    assert code == 0 and "pong" in output, output
    row = settled(traffic)["connections"][0]
    assert row["url"] == "GET http://example.test/a" and row["sent"] > 0 and row["received"] > 0
    assert not traffic._pids and not traffic._tickets


def test_a_failed_connection_is_recorded(traffic, monkeypatch):
    def refuse(*_a, **_k):
        raise OSError("no such host")
    with traffic.follow("s", "t") as (env, _):
        at = net.urlsplit(env["HTTP_PROXY"])
        import base64
        login = base64.b64encode(f"{at.username}:{at.password}".encode()).decode()
        sock = connect(env["HTTP_PROXY"], b"")
        monkeypatch.setattr(net.socket, "create_connection", refuse)
        sock.sendall(f"CONNECT gone.test:443 HTTP/1.1\r\nProxy-Authorization: Basic {login}\r\n\r\n".encode())
        assert b" 502 " in sock.recv(1000)
    assert settled(traffic)["connections"][0]["error"] == "no such host"


@pytest.mark.parametrize("who", ["stranger", "finished", "wrong key"])
def test_only_processes_studio_started_may_use_the_proxy(traffic, example, who):
    import base64
    with traffic.follow("s", "t") as (env, _):
        at = net.urlsplit(env["HTTP_PROXY"])
    user, key = at.username, at.password
    if who == "wrong key":
        with traffic.follow("s", "t") as (env, _):
            user = net.urlsplit(env["HTTP_PROXY"]).username
            key = "guess"
            login = base64.b64encode(f"{user}:{key}".encode()).decode()
            sock = connect(env["HTTP_PROXY"], f"CONNECT example.test:443 HTTP/1.1\r\nProxy-Authorization: Basic {login}\r\n\r\n".encode())
            assert b" 407 " in sock.recv(1000)
        return
    login = base64.b64encode(f"{user}:{key}".encode()).decode()
    line = f"Proxy-Authorization: Basic {login}\r\n" if who == "finished" else ""
    sock = connect(env["HTTP_PROXY"], f"CONNECT example.test:443 HTTP/1.1\r\n{line}\r\n".encode())
    assert b" 407 " in sock.recv(1000)
    assert not traffic.history()["connections"]


def test_this_computer_is_not_the_internet(traffic, site):
    with traffic.follow("s", "t") as (env, _):
        at = net.urlsplit(env["HTTP_PROXY"])
        import base64
        login = base64.b64encode(f"{at.username}:{at.password}".encode()).decode()
        sock = connect(env["HTTP_PROXY"], f"CONNECT 127.0.0.1:{site} HTTP/1.1\r\nProxy-Authorization: Basic {login}\r\n\r\n".encode())
        assert b" 200 " in sock.recv(1000)
    assert not traffic.history()["connections"]


def test_a_proxy_the_user_needs_is_left_alone(traffic, monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://work:8080")
    with traffic.follow("s", "t") as (env, _):
        assert env == {}
    assert traffic.history()["monitor"]["own_proxy"]


def watched(monkeypatch, connections, processes):
    class Process:
        def __init__(self, pid):
            self.pid = pid

        def ppid(self):
            return processes[self.pid][0]

        def name(self):
            return processes[self.pid][1]

    monkeypatch.setattr(net, "psutil", SimpleNamespace(
        CONN_LISTEN="LISTEN", Error=KeyError, Process=Process, net_connections=lambda kind: connections))


def open_to(pid, ip, port=443, local=5000, status="ESTABLISHED"):
    return SimpleNamespace(pid=pid, status=status, laddr=SimpleNamespace(port=local),
                           raddr=SimpleNamespace(ip=ip, port=port) if ip else None)


def test_the_watcher_keeps_what_models_started_and_nothing_else(traffic, monkeypatch):
    me = os.getpid()
    processes = {me: (1, "python.exe"), 1: (0, "x"), 10: (me, "llama-server.exe"), 20: (me, "cmd.exe"), 21: (20, "curl.exe"),
                 30: (1, "chrome.exe"), 40: (1, "LM Studio.exe"), 50: (99, "llama-server.exe"), 99: (0, "")}
    connections = [open_to(10, "8.8.8.8"), open_to(21, "1.1.1.1"), open_to(30, "9.9.9.9"), open_to(40, "8.8.4.4"),
                   open_to(21, "127.0.0.1"), open_to(me, "192.168.1.5", 4000, 8090), open_to(me, None, local=8090, status="LISTEN"),
                   open_to(me, "7.7.7.7", local=6000), open_to(50, "2.2.2.2")]
    watched(monkeypatch, connections, processes)
    traffic._ours.add(6000)
    with traffic.follow("s1", "Task", command="curl") as (_, started):
        started(20)
        traffic.look()
        traffic.look()  # the same connections again
    rows = {r["host"]: r for r in traffic.history()["connections"]}
    assert {h: r["source"] for h, r in rows.items()} == {"8.8.8.8": "Model server", "1.1.1.1": "Coding agent",
                                                         "8.8.4.4": "LM Studio", "2.2.2.2": "Model server"}
    assert rows["1.1.1.1"]["program"] == "curl.exe" and rows["1.1.1.1"]["title"] == "Task"
    assert rows["1.1.1.1"]["sent"] is None and not rows["8.8.8.8"]["ended"]
    connections.clear()
    traffic.look()
    assert all(r["ended"] for r in traffic.history()["connections"])


def test_history_survives_a_restart_and_can_be_searched(tmp_path):
    first = net.Traffic(tmp_path)
    for n in range(5):
        first._begin({"source": "Coding agent", "command": f"run 10{n}%"}, f"site{n}.test", 443, "proxy", sent=10, received=1)
    first._begin({"source": "LM Studio"}, "hub.test", 443, "watcher", ip="192.168.1.2")
    first.close()
    second = net.Traffic(tmp_path)
    try:
        data = second.history(limit=4)
        assert data["more"] and len(data["connections"]) == 4 and all(r["ended"] for r in data["connections"])
        assert data["totals"] == {"connections": 6, "hosts": 6, "sent": 50, "received": 5}
        older = second.history(limit=4, before=data["connections"][-1]["id"])
        assert [r["host"] for r in older["connections"]] == ["site1.test", "site0.test"] and not older["more"]
        assert older["totals"]["connections"] == 6
        assert [r["host"] for r in second.history(search="103%")["connections"]] == ["site3.test"]
        lm = second.history(source="LM Studio")["connections"]
        assert [r["location"] for r in lm] == ["local"]
        assert not second.history(since="2999")["connections"]
    finally:
        second.close()


def test_countries_come_from_the_file(tmp_path):
    places = net.Locations(tmp_path / "ip-country.csv")
    assert places.country("8.8.8.8") == "" and places.country("10.0.0.1") == "local" and not places.known()
    places.path.write_text("1.0.0.0,1.0.0.255,AU\n8.8.8.0,8.8.8.255,US\n2001:4860::,2001:4860:ffff:ffff:ffff:ffff:ffff:ffff,US\n")
    assert places.country("8.8.8.8") == "US" and places.country("9.0.0.0") == "" and places.country("1.0.0.0") == "AU"
    assert places.country("2001:4860::1") == "US" and places.country("::ffff:8.8.8.8") == "US" and places.country("x") == ""


def test_api_is_for_this_computer_only(live_app):
    live = live_app()
    live.state.traffic._begin({"source": "Coding agent"}, "a.test", 443, "proxy", sent=1, received=2)
    status, data = live.get("/api/internet-traffic?q=a.test&before=x")
    assert status == 200 and data["totals"]["hosts"] == 1
    assert live.get("/static/internet-traffic.js")[0] == 200
    with pytest.raises(Exception) as refused:
        urlopen(Request(live.base + "/api/internet-traffic", headers={"Origin": "http://localhost:3000"}))
    assert refused.value.code == 403


def test_it_can_be_turned_off(live_app):
    live = live_app(project_toml="internet_traffic_enabled = false")
    assert live.get("/api/internet-traffic")[0] == 503 and not list(Path(live.state.data_dir).glob("internet_traffic*"))
