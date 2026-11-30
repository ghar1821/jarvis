"""
Tests for jarvis/kb/serve.py — `kb serve`'s sync loop bookkeeping and the last-sync line `kb doctor` shows.

The loop itself (start Chroma, sync, wait) is a thin wrapper verified by
running it; what is tested here is everything a user relies on to know
whether it is working: the outcome of each sync pass is recorded, a failing
pass is recorded rather than raised, and `kb doctor` reports both honestly.
"""

import pytest

from jarvis.kb import serve
from jarvis.kb.serve import _wait_until_answering, last_sync, read_status, run_sync, write_status


def test_status_file_round_trips_and_tolerates_garbage(tmp_path):
    status_file = tmp_path / "serve_status.json"
    assert read_status(status_file) == {}

    write_status({"pid": 1, "started_at": "now"}, status_file)
    assert read_status(status_file) == {"pid": 1, "started_at": "now"}

    status_file.write_text("{not json")
    assert read_status(status_file) == {}


def test_a_successful_sync_records_its_counts(tmp_path, monkeypatch):
    status_file = tmp_path / "serve_status.json"
    write_status({"pid": 1}, status_file)
    monkeypatch.setattr("jarvis.kb.mirror.sync_all",
                        lambda store=None: {"notes_added": 2, "papers_deleted": 1})

    assert run_sync(status_file) is True

    last_sync = read_status(status_file)["last_sync"]
    assert last_sync["ok"] is True
    assert last_sync["counts"] == {"notes_added": 2, "papers_deleted": 1}
    assert read_status(status_file)["pid"] == 1  # the rest of the file survives


def test_a_failed_sync_is_recorded_not_raised_and_reconnects_next_time(tmp_path, monkeypatch):
    """
    One bad pass must not take the server down. The error is kept for
    `kb doctor`, and the cached store is dropped so the next pass reconnects
    (after `kb rebuild` the old handle names a collection that is gone).
    """
    status_file = tmp_path / "serve_status.json"
    forgotten = []

    def broken_sync(store=None):
        raise RuntimeError("Collection [abc] does not exist")

    monkeypatch.setattr("jarvis.kb.mirror.sync_all", broken_sync)
    monkeypatch.setattr("jarvis.kb.store.forget_store", lambda: forgotten.append(True))

    assert run_sync(status_file) is False

    last_sync = read_status(status_file)["last_sync"]
    assert last_sync["ok"] is False and "does not exist" in last_sync["error"]
    assert forgotten == [True]


def test_last_sync_before_serve_has_ever_run(tmp_path):
    """No status file is not a failure: kb serve has simply never run."""
    ok, line = last_sync(tmp_path / "missing.json")
    assert ok and "never run" in line


def test_last_sync_reports_only_what_changed(tmp_path):
    status_file = tmp_path / "serve_status.json"
    write_status({
        "pid": 123,
        "started_at": "2026-11-26T09:00:00+00:00",
        "last_sync": {"at": "2026-11-26T09:30:00+00:00", "ok": True,
                      "counts": {"notes_added": 0, "papers_added": 3}},
    }, status_file)

    ok, line = last_sync(status_file)

    assert ok
    assert "papers_added 3" in line and "notes_added" not in line


def test_last_sync_says_when_it_failed_and_why(tmp_path):
    status_file = tmp_path / "serve_status.json"
    write_status({
        "pid": 123,
        "started_at": "earlier",
        "last_sync": {"at": "earlier", "ok": False, "error": "vault unreadable"},
    }, status_file)

    ok, line = last_sync(status_file)

    assert not ok
    assert "FAILED" in line and "vault unreadable" in line


class _DeadChild:
    """A Chroma child that exited at once — e.g. the port was already taken."""

    returncode = 1

    def poll(self):
        return self.returncode


def test_start_up_explains_a_chroma_that_exits_immediately():
    """The usual cause is a second `kb serve` on the same port; say so."""
    with pytest.raises(RuntimeError, match="already using port 8321"):
        _wait_until_answering(_DeadChild(), 8321, timeout=2)


# ── The real index server ──────────────────────────────────────────────────────

def _free_port() -> int:
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def running_server(tmp_path, monkeypatch):
    """
    The real Chroma server, started the way `kb serve` starts it, on a free
    port with its index and token in tmp_path. Nothing under ~/.jarvis is
    touched: the token file location is pointed at tmp_path too.
    """
    import subprocess

    from jarvis.kb import serve, store

    token_file = serve.ensure_server_token(tmp_path / "state" / "server_token")
    monkeypatch.setattr(store, "TOKEN_FILE", token_file)
    rag_dir = tmp_path / "rag"
    rag_dir.mkdir()
    port = _free_port()
    child = subprocess.Popen(
        serve.server_command(port),
        env=serve.server_environment(rag_dir, token_file),
        cwd=rag_dir,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_until_answering(child, port, timeout=60)
        yield port, token_file
    finally:
        serve._stop_chroma(child)


def test_the_server_refuses_a_request_without_the_token(running_server):
    """
    Any program on this machine can reach 127.0.0.1. Without the token it
    must get nothing: not a list of collections, not a document.
    """
    import urllib.error
    import urllib.request

    port, _ = running_server
    url = f"http://127.0.0.1:{port}/api/v2/tenants/default_tenant/databases/default_database/collections"
    with pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(url, timeout=10)
    assert refused.value.code in (401, 403)


def test_the_server_accepts_the_token_and_names_a_wrong_one(running_server):
    from jarvis.core.errors import ServerAuthError
    from jarvis.kb.store import _server_client

    port, token_file = running_server
    client = _server_client(port)
    client.get_or_create_collection("probe").add(ids=["a"], embeddings=[[0.1, 0.2]], documents=["x"])
    assert client.get_collection("probe").count() == 1

    token_file.write_text("not-the-token")
    with pytest.raises(ServerAuthError, match="refused this process's token"):
        _server_client(port)
