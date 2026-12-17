"""Offline tests for exact terminal restore and the private Qterm bridge."""
from __future__ import annotations

import json
import os
import shlex
import socket
import sys
import threading
import time
import uuid
from types import SimpleNamespace

import pytest

from fakes import FakeResponses, say
from pty_driver import Pty, environment
from repl_driver import Driver, wait_until
from freehand import cli, qterm_bridge, qterm_recovery, session, ui
from freehand.runtime.agent import Agent


HELPER = r"""
import os, socket, sys, threading
if sys.argv[1:] != ["freehand", "bridge"]:
    sys.exit(2)
sock = socket.create_connection(("127.0.0.1", int(os.environ["QTERM_TEST_BRIDGE_PORT"])))
sys.stderr.write("private helper diagnostic\n")
sys.stderr.flush()
def from_freehand():
    try:
        while True:
            data = sys.stdin.buffer.read1(8192)
            if not data:
                break
            sock.sendall(data)
    except OSError:
        pass
    finally:
        try:
            sock.shutdown(socket.SHUT_WR)
        except OSError:
            pass
threading.Thread(target=from_freehand, daemon=True).start()
try:
    while True:
        data = sock.recv(8192)
        if not data:
            break
        sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()
except (OSError, BrokenPipeError):
    pass
"""


class Peer:
    def __init__(self):
        self.listener = socket.socket()
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen()
        self.listener.settimeout(8)
        self.port = self.listener.getsockname()[1]
        self.sock = None
        self.messages = []
        self.condition = threading.Condition()

    def accept(self):
        self.sock, _ = self.listener.accept()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        pending = b""
        sock = self.sock
        try:
            while True:
                data = sock.recv(16384)
                if not data:
                    return
                pending += data
                while b"\n" in pending:
                    line, pending = pending.split(b"\n", 1)
                    with self.condition:
                        self.messages.append(json.loads(line))
                        self.condition.notify_all()
        except OSError:
            return

    def send(self, message):
        self.sock.sendall(json.dumps(message, separators=(",", ":")).encode() + b"\n")

    def mark(self):
        with self.condition:
            return len(self.messages)

    def wait(self, predicate, start=0, timeout=8):
        deadline = time.monotonic() + timeout
        with self.condition:
            while True:
                for message in self.messages[start:]:
                    if predicate(message):
                        return message
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise AssertionError("timed out waiting for bridge message")
                self.condition.wait(remaining)

    def close(self):
        if self.sock is not None:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            self.sock.close()
            self.sock = None
        self.listener.close()


def install_helper(tmp_path, monkeypatch, peer):
    binary = tmp_path / "bin"
    binary.mkdir(exist_ok=True)
    executable = binary / "qsh"
    executable.write_text("#!/usr/bin/env bash\nexec " + shlex.quote(sys.executable) + " -u -c "
                          + shlex.quote(HELPER) + ' "$@"\n', encoding="utf-8")
    executable.chmod(0o700)
    monkeypatch.setenv("PATH", str(binary) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setenv("QTERM", "1")
    monkeypatch.setenv("QTERM_TEST_BRIDGE_PORT", str(peer.port))
    monkeypatch.setenv("QTERM_JWT", "private-test-token")
    monkeypatch.delenv("QTERM_FREEHAND_LAUNCH_ID", raising=False)


def connect(peer):
    peer.accept()
    hello = peer.wait(lambda message: message["type"] == "hello")
    epoch = str(uuid.uuid4())
    peer.send({"type": "hello", "version": 1, "bridgeepoch": epoch})
    return hello, epoch


def ready(peer, sid, start=0):
    return peer.wait(lambda message: message["type"] == "state" and message["sessionid"] == sid
                     and message["state"] == "idle" and message["empty"], start)


def submit(peer, hello, epoch, state, text, *, requestid=None, ttl=3000):
    requestid = requestid or str(uuid.uuid4())
    peer.send({"type": "submit", "version": 1, "bridgeepoch": epoch, "launchid": hello["launchid"],
               "requestid": requestid, "sessiongeneration": state["sessiongeneration"],
               "sessionid": state["sessionid"], "editorrevision": state["editorrevision"],
               "ttlms": ttl, "text": text})
    return requestid


def ack(peer, requestid, start=0):
    return peer.wait(lambda message: message["type"] == "ack" and message["requestid"] == requestid, start)


@pytest.fixture
def integrated(tmp_path, monkeypatch):
    peer = Peer()
    install_helper(tmp_path, monkeypatch, peer)
    server = FakeResponses([[say("done")]] * 8)
    session.save_setting("api_base", server.url)
    directory = session.create(tmp_path, interactive=True)
    recovery = qterm_recovery.Recovery.new()
    bridge = qterm_bridge.Bridge.start(tmp_path, recovery)
    assert bridge is not None
    hello, epoch = connect(peer)
    initial = peer.wait(lambda message: message["type"] == "state")
    assert initial["sessionid"] == "" and initial["sessiongeneration"] == 0
    lease = qterm_bridge.SessionLease(directory)
    driver = Driver(directory, tmp_path, bridge=bridge, lease=lease, lease_sessions=True, recovery=recovery)
    try:
        yield driver, bridge, peer, hello, epoch, server
    finally:
        if driver.thread.is_alive():
            if driver.app.busy:
                driver.send("\x03")
                wait_until(lambda: not driver.app.busy, timeout=10, what="turn cleanup")
            driver.send("\x15")
            driver.quit()
        else:
            driver._pipe.__exit__(None, None, None)
        driver.app.close_lease()
        bridge.close()
        recovery.close()
        peer.close()
        server.close()


def session_tree(root):
    if not root.exists():
        return {}
    found = {}
    for path in root.rglob("*"):
        relative = str(path.relative_to(root))
        if path.is_symlink():
            found[relative] = ("link", os.readlink(path))
        elif path.is_file():
            found[relative] = ("file", path.read_bytes())
        else:
            found[relative] = ("dir",)
    return found


def test_capabilities_are_offline_even_with_invalid_settings(isolated_home, capsys):
    isolated_home.mkdir()
    (isolated_home / "config.json").write_text("not json", encoding="utf-8")
    assert cli.main(["--qterm-capabilities"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "protocol": 1, "resumeexact": True, "nativebridge": True, "idlesubmit": True, "recovery": True,
    }
    assert not (isolated_home / "sessions").exists()


@pytest.mark.parametrize("case", ["missing", "prefix", "wrong-cwd", "wrong-id", "wrong-workdir", "session-link",
                                 "config-link", "home-link", "missing-prompt", "missing-transcript", "bad-config"])
def test_exact_resume_rejects_invalid_identity_without_session_changes(case, tmp_path, isolated_home,
                                                                        monkeypatch):
    monkeypatch.delenv("QTERM", raising=False)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.chdir(tmp_path)
    directory = session.create(tmp_path, interactive=True)
    sid = directory.name
    if case == "missing":
        sid = sid[:-1] + ("0" if sid[-1] != "0" else "1")
    elif case == "prefix":
        sid = sid[:-1]
    elif case == "wrong-cwd":
        other = tmp_path / "other"
        other.mkdir()
        monkeypatch.chdir(other)
    elif case == "wrong-id":
        info = directory / "session.json"
        data = json.loads(info.read_text())
        data["id"] = "20200101-000000-000000"
        info.write_text(json.dumps(data))
    elif case == "wrong-workdir":
        config = directory / "config.json"
        data = json.loads(config.read_text())
        other = tmp_path / "other"
        other.mkdir()
        data["workdir"] = str(other)
        config.write_text(json.dumps(data))
    elif case == "session-link":
        sid = sid[:-1] + ("0" if sid[-1] != "0" else "1")
        (directory.parent / sid).symlink_to(directory, target_is_directory=True)
    elif case == "config-link":
        config = directory / "config.json"
        target = tmp_path / "config-copy.json"
        target.write_bytes(config.read_bytes())
        config.unlink()
        config.symlink_to(target)
    elif case == "home-link":
        alias = tmp_path / "home-link"
        alias.symlink_to(isolated_home, target_is_directory=True)
        monkeypatch.setenv("FREEHAND_HOME", str(alias))
    elif case == "missing-prompt":
        (directory / "prompt.md").unlink()
    elif case == "missing-transcript":
        state = directory / ".state"
        state.mkdir()
        (state / "meta.json").write_text('{"turn":1}')
    elif case == "bad-config":
        config = directory / "config.json"
        data = json.loads(config.read_text())
        data["progress_updates"] = "invalid"
        config.write_text(json.dumps(data))
    before = session_tree(isolated_home / "sessions")
    assert cli.main(["--resume-exact", sid]) == 2
    assert session_tree(isolated_home / "sessions") == before


@pytest.mark.parametrize("extra", [
    ["-c"], ["--resume"], ["--resume", "20200101-000000-000000"], ["--fork"], ["--fork-session"],
    ["-p", "message"], ["--json"], ["status"], ["first message"],
    ["--resume-exact", "20200101-000000-000000"],
])
def test_exact_resume_rejects_conflicting_modes_before_creating_a_session(extra, tmp_path, isolated_home,
                                                                         monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    assert cli.main(["--resume-exact", "20200101-000000-000000", *extra]) == 2
    assert not (isolated_home / "sessions").exists()


def test_exact_restore_replays_no_prompt_and_excludes_a_second_interactive_owner(tmp_path, isolated_home, monkeypatch):
    monkeypatch.delenv("QTERM", raising=False)
    server = FakeResponses([[say("earlier reply")]])
    session.save_setting("api_base", server.url)
    directory = session.create(tmp_path, interactive=True)
    agent = Agent(directory)
    agent.start()
    agent.submit("earlier message")
    transcript = (directory / "transcript.json").read_bytes()
    env = environment(tmp_path, isolated_home)
    env.pop("QTERM", None)
    first = Pty(["--resume-exact", directory.name], tmp_path, env)
    second = None
    try:
        first.wait_for("Resumed")
        second = Pty(["--resume-exact", directory.name], tmp_path, env)
        assert second.wait_exit() == 2
        assert "interactive owner" in second.text
        assert first.proc.poll() is None
        assert (directory / "transcript.json").read_bytes() == transcript
        assert len(server.requests) == 1
        assert [p.name for p in (isolated_home / "sessions").iterdir()] == [directory.name]
        first.send("\x04")
        assert first.wait_exit() == 0
    finally:
        first.close()
        if second:
            second.close()
        server.close()


def test_exact_restore_does_not_recreate_session_removed_before_lock(tmp_path, isolated_home, monkeypatch):
    monkeypatch.delenv("QTERM", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    directory = session.create(tmp_path, interactive=True)
    removed = tmp_path / "removed-session"
    original_probe = qterm_bridge.session_available

    def remove_before_probe(current):
        directory.rename(removed)
        return original_probe(current)

    monkeypatch.setattr(qterm_bridge, "session_available", remove_before_probe)
    assert cli.main(["--resume-exact", directory.name]) == 2
    assert not directory.exists()
    assert not list((isolated_home / "sessions").iterdir())
    assert not (removed / ".state").exists()


@pytest.mark.skipif(qterm_bridge.fcntl is None, reason="exact terminal resume requires POSIX locks")
@pytest.mark.parametrize("stage", ["before-agent", "during-agent", "after-load", "replacement"])
def test_exact_restore_keeps_the_admitted_directory(tmp_path, isolated_home, monkeypatch, stage):
    monkeypatch.delenv("QTERM", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    directory = session.create(tmp_path, interactive=True)
    held = tmp_path / "held-session"
    saved = {path.name: path.read_bytes() for path in directory.iterdir() if path.is_file()}
    original_agent, original_load = ui.Agent, Agent.load_initial_state
    original_mkdir = type(directory).mkdir
    constructing = False

    def forbidden_hook(*args, **kwargs):
        pytest.fail("a refused exact open ran session-start hooks")

    def mkdir(path, *args, **kwargs):
        result = original_mkdir(path, *args, **kwargs)
        if constructing and stage == "during-agent" and path == directory / "log":
            directory.rename(held)
        return result

    def construct(*args, **kwargs):
        nonlocal constructing
        if stage in ("before-agent", "replacement"):
            directory.rename(held)
        if stage == "replacement":
            directory.mkdir()
            for name, data in saved.items():
                (directory / name).write_bytes(data)
            (directory / ".state").mkdir()
            for name in ("session.lock", "qterm-interactive.lock"):
                os.link(held / ".state" / name, directory / ".state" / name)
        constructing = True
        try:
            return original_agent(*args, **kwargs)
        finally:
            constructing = False

    def load(agent):
        result = original_load(agent)
        if stage == "after-load":
            directory.rename(held)
        return result

    monkeypatch.setattr(ui.hooks, "attach", forbidden_hook)
    monkeypatch.setattr(ui, "Agent", construct)
    monkeypatch.setattr(Agent, "load_initial_state", load)
    monkeypatch.setattr(type(directory), "mkdir", mkdir)
    assert cli.main(["--resume-exact", directory.name]) == 2
    for name, data in saved.items():
        assert (held / name).read_bytes() == data
    if stage == "replacement":
        assert {path.name: path.read_bytes() for path in directory.iterdir() if path.is_file()} == saved
        assert not (directory / "log").exists()
    else:
        assert not directory.exists()
        assert not list((isolated_home / "sessions").iterdir())


def repairable_session(cwd):
    directory = session.create(cwd, interactive=True)
    agent = Agent(directory)
    agent.start()
    agent.items = [{"type": "function_call", "call_id": "unfinished", "name": "bash", "arguments": "{}"}]
    agent.meta["turn"] = 1
    agent.save_transcript()
    agent.save_meta()
    return directory


@pytest.mark.skipif(qterm_bridge.fcntl is None, reason="exact terminal resume requires POSIX locks")
@pytest.mark.parametrize("missing", ["config.json", "prompt.md", ".state/meta.json", "transcript.json"])
def test_exact_restore_does_not_initialize_missing_saved_files(tmp_path, isolated_home, monkeypatch, missing):
    monkeypatch.delenv("QTERM", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    directory = repairable_session(tmp_path)
    original_agent = ui.Agent
    saved = {path.relative_to(directory): path.read_bytes()
             for path in directory.rglob("*") if path.is_file()}
    def construct(*args, **kwargs):
        agent = original_agent(*args, **kwargs)
        (directory / missing).unlink()
        return agent

    def forbidden_hook(*args, **kwargs):
        pytest.fail("a refused exact open ran session-start hooks")

    monkeypatch.setattr(ui, "Agent", construct)
    monkeypatch.setattr(ui.hooks, "attach", forbidden_hook)
    assert cli.main(["--resume-exact", directory.name]) == 2
    assert not (directory / missing).exists()
    for path, data in saved.items():
        if str(path) != missing:
            assert (directory / path).read_bytes() == data


@pytest.mark.skipif(qterm_bridge.fcntl is None, reason="exact terminal resume requires POSIX locks")
@pytest.mark.parametrize("invalid", [True, False])
def test_exact_restore_admits_before_native_repair(tmp_path, isolated_home, monkeypatch, invalid):
    monkeypatch.delenv("QTERM", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    server = FakeResponses([])
    try:
        session.save_setting("api_base", server.url)
        directory = repairable_session(tmp_path)
        config = directory / "config.json"
        if invalid:
            data = json.loads(config.read_text())
            data["api_base"] = "http://["
            config.write_text(json.dumps(data))
        saved = {path.relative_to(directory): path.read_bytes()
                 for path in directory.rglob("*") if path.is_file()}
        saved_identity = (directory / "session.json").read_bytes()
        attached = []
        monkeypatch.setattr(ui.hooks, "attach", lambda *args: attached.append(directory.name))
        monkeypatch.setattr(ui.Interactive, "run", lambda self: 0)
        assert cli.main(["--resume-exact", directory.name]) == (2 if invalid else 0)
        assert attached == ([] if invalid else [directory.name])
        assert server.requests == []
        if invalid:
            for path, data in saved.items():
                assert (directory / path).read_bytes() == data
        else:
            transcript = json.loads((directory / "transcript.json").read_text())
            assert any(item.get("type") == "function_call_output" and item.get("call_id") == "unfinished"
                       for item in transcript["items"])
            assert (directory / "session.json").read_bytes() == saved_identity
    finally:
        server.close()


@pytest.mark.parametrize("surface", ["native-lock", "message-save", "image-store", "legacy-snapshot", "bash-workdir"])
def test_exact_session_writers_do_not_resurrect_a_missing_root(tmp_path, isolated_home, monkeypatch, surface):
    directory = session.create(tmp_path, interactive=True)
    agent = Agent(directory, existing_root=directory.stat())
    agent.start()
    held = tmp_path / "held-session"
    if surface == "native-lock":
        directory.rename(held)
        with pytest.raises(OSError), agent._session_lock():
            pytest.fail("a missing exact session acquired its native lock")
    elif surface == "message-save":
        original_check = agent.check_session_root

        def move_after_check():
            original_check()
            directory.rename(held)

        monkeypatch.setattr(agent, "check_session_root", move_after_check)
        app = ui.Interactive.__new__(ui.Interactive)
        app.dir, app.agent = directory, agent
        with pytest.raises(OSError):
            app.save_messages([{"text": "never saved"}])
    elif surface == "image-store":
        directory.rename(held)
        with pytest.raises(OSError):
            ui.export.store_image(directory, b"never saved", create_parents=False)
    elif surface == "bash-workdir":
        agent.cfg["workdir"] = str(directory)
        original_check = agent.check_session_root

        def move_after_check():
            original_check()
            directory.rename(held)

        monkeypatch.setattr(agent, "check_session_root", move_after_check)
        with pytest.raises(OSError):
            agent.tool_bash({"command": "true"}, 1)
    else:
        legacy = directory / "snapshots.git"
        legacy.mkdir()
        (legacy / "HEAD").write_text("ref: refs/heads/main\n")

        def move_after_check():
            agent.check_session_root()
            directory.rename(held)

        snapshots = ui.Snapshots(directory, tmp_path, session_guard=move_after_check)
        with pytest.raises(OSError), snapshots._locked():
            pytest.fail("a vanished exact session recreated its legacy snapshot store")
    assert not directory.exists()
    assert not list((isolated_home / "sessions").iterdir())
    assert not (held / "messages.json").exists()


@pytest.mark.skipif(qterm_bridge.fcntl is None, reason="exact terminal resume requires POSIX locks")
@pytest.mark.parametrize("failure", ["none", "busy", "interrupted"])
def test_session_lease_owns_its_directory_pin(tmp_path, isolated_home, monkeypatch, failure):
    directory = session.create(tmp_path, interactive=True)
    original_open = os.open
    opened, directories = [], []

    def open_file(path, *args, **kwargs):
        fd = original_open(path, *args, **kwargs)
        if path in (directory, directory / ".state" / "qterm-interactive.lock"):
            opened.append(fd)
        if path == directory:
            directories.append(fd)
        return fd

    def busy(path):
        raise OSError("busy")

    def interrupted(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "open", open_file)
    if failure == "busy":
        monkeypatch.setattr(qterm_bridge, "_lock_file", busy)
        with pytest.raises(OSError):
            qterm_bridge.SessionLease(directory)
    elif failure == "interrupted":
        monkeypatch.setattr(qterm_bridge.fcntl, "flock", interrupted)
        with pytest.raises(KeyboardInterrupt):
            qterm_bridge.SessionLease(directory)
    else:
        lease = qterm_bridge.SessionLease(directory)
        assert lease.valid()
        assert len(directories) == 1
        assert os.path.samestat(os.fstat(directories[0]), directory.stat())
        lease.close()
        assert not lease.valid()
    assert len(directories) == 1
    for fd in opened:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_exact_session_loss_is_reported_by_the_turn_worker(tmp_path, isolated_home, monkeypatch):
    directory = session.create(tmp_path, interactive=True)
    agent = Agent(directory, existing_root=directory.stat())
    agent.start()
    shown = []
    app = ui.Interactive.__new__(ui.Interactive)
    app.agent, app.turns_started = agent, 0
    app.queued, app.sent_as, app.prompt = [], {}, None
    app.queue_lock = threading.RLock()
    app.renderer = SimpleNamespace(stream_chars=0, info=lambda text: shown.append(text.plain), close_line=lambda: None)
    app._qterm_changed = lambda: None
    app.refresh = lambda: None
    held = tmp_path / "held-session"

    def send(text, images):
        directory.rename(held)
        return ui.Interactive.send(app, text, images)

    app.send = send
    app.start_turn("never sent")
    app.worker.join(2)
    assert not app.worker.is_alive()
    assert not app.busy
    assert any("exact session directory is missing or changed" in text for text in shown)
    assert not directory.exists()


@pytest.mark.skipif(qterm_bridge.fcntl is None, reason="exact terminal resume requires POSIX locks")
def test_exact_session_loss_before_enter_keeps_the_interface_running(tmp_path, isolated_home, monkeypatch):
    monkeypatch.delenv("QTERM", raising=False)
    monkeypatch.setattr(ui.Interactive, "refresh_models_later", lambda self: None)
    monkeypatch.setattr(ui, "warm_models", lambda cfg: None)
    server = FakeResponses([])
    driver = None
    try:
        session.save_setting("api_base", server.url)
        directory = session.create(tmp_path, interactive=True)
        driver = Driver(directory, tmp_path, lease_sessions=True, exact_initial=True)
        held = tmp_path / "held-session"
        directory.rename(held)
        driver.send("never sent\r")
        wait_until(lambda: "exact session directory is missing or changed" in driver.out,
                   what="visible missing-session error")
        driver.wait_idle()
        assert driver.thread.is_alive()
        assert driver.rc is None
        assert not driver.app.busy
        assert server.requests == []
        assert not directory.exists()
        driver.quit()
        assert not directory.exists()
    finally:
        if driver is not None:
            if driver.thread.is_alive():
                driver.quit()
            driver.app.close_lease()
        server.close()


def test_exact_restore_lock_race_does_not_initialize_agent(tmp_path, isolated_home, monkeypatch):
    monkeypatch.delenv("QTERM", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    directory = session.create(tmp_path, interactive=True)
    lease = qterm_bridge.SessionLease(directory)
    lease.close()
    with qterm_bridge.locked_session(directory):
        before = session_tree(isolated_home / "sessions")
        monkeypatch.setattr(qterm_bridge, "session_available", lambda _: True)
        assert cli.main(["--resume-exact", directory.name]) == 2
        assert session_tree(isolated_home / "sessions") == before


def test_exact_restore_revalidates_identity_under_startup_lock(tmp_path, isolated_home, monkeypatch):
    monkeypatch.delenv("QTERM", raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    directory = session.create(tmp_path, interactive=True)
    lease = qterm_bridge.SessionLease(directory)
    lease.close()
    with qterm_bridge.locked_session(directory):
        pass
    before = session_tree(isolated_home / "sessions")
    original, calls = session.exact, []

    def changing_identity(*args, **kwargs):
        calls.append(None)
        return original(*args, **kwargs) if len(calls) < 3 else None

    monkeypatch.setattr(session, "exact", changing_identity)
    assert cli.main(["--resume-exact", directory.name]) == 2
    assert len(calls) == 3
    assert session_tree(isolated_home / "sessions") == before


def test_bridge_revisions_drafts_plain_text_and_single_use(integrated, monkeypatch):
    driver, bridge, peer, hello, epoch, server = integrated
    def forbidden(*args, **kwargs):
        raise AssertionError("generated text reached human-input dispatch")

    monkeypatch.setattr(driver.app, "handle", forbidden)
    monkeypatch.setattr(driver.app, "compose", forbidden)
    sid = driver.app.dir.name
    state = ready(peer, sid)
    mark = peer.mark()
    heartbeat = ready(peer, sid, mark)
    assert heartbeat["sequence"] > state["sequence"]
    assert heartbeat["editorrevision"] == state["editorrevision"]
    assert hello["cwd"] == str(driver.app.cwd.resolve())
    assert hello["home"] == str(session.effective_home().resolve())
    assert "private-test-token" not in json.dumps(peer.messages)

    driver.send("human draft")
    wait_until(lambda: driver.app.prompt.buffer.text == "human draft", what="human draft")
    peer.wait(lambda message: message["type"] == "state" and message["sessionid"] == sid
              and not message["empty"] and message["editorrevision"] > state["editorrevision"], mark)
    requestid = submit(peer, hello, epoch, state, "do not send")
    assert ack(peer, requestid)["reason"] == "stale"
    assert driver.app.prompt.buffer.text == "human draft"
    assert not server.requests

    mark = peer.mark()
    driver.send("\x15")
    wait_until(lambda: driver.app.prompt.buffer.text == "", what="cleared draft")
    current = ready(peer, sid, mark)
    for text, reason in [("  !echo wrong", "commands-not-supported"), (" /new", "commands-not-supported"),
                         ("bad\x1btext", "invalid"), ("bad\x85text", "invalid"), (" \n ", "invalid"),
                         ("x" * (qterm_bridge.MAX_TEXT + 1), "invalid")]:
        requestid = submit(peer, hello, epoch, current, text)
        refused = ack(peer, requestid)
        assert (refused["status"], refused["reason"]) == ("refused", reason)
    assert not server.requests and driver.app.prompt.buffer.text == ""

    text = "plain @missing\nkeep  spaces"
    requestid = submit(peer, hello, epoch, current, text)
    accepted = ack(peer, requestid)
    assert (accepted["status"], accepted["reason"]) == ("accepted", "")
    wait_until(lambda: len(server.requests) == 1, what="fake model request")
    driver.wait_idle()
    users = [item for item in server.requests[0]["input"] if item.get("role") == "user"]
    assert users[-1]["content"][0]["text"].endswith(text)
    assert text not in driver.app.prompt.buffer.history.get_strings()
    mark = peer.mark()
    submit(peer, hello, epoch, current, text, requestid=requestid)
    assert ack(peer, requestid, mark)["status"] == "accepted"
    assert len(server.requests) == 1
    recent = peer.wait(lambda message: message["type"] == "state" and any(
        entry["requestid"] == requestid and entry["status"] == "accepted" for entry in message["ledger"]))
    assert text not in json.dumps(recent) and "private-test-token" not in json.dumps(recent)
    assert bridge.connected


def test_edit_then_erase_invalidates_the_old_ready_revision(integrated):
    driver, _, peer, hello, epoch, server = integrated
    state = ready(peer, driver.app.dir.name)
    mark = peer.mark()
    driver.send("x\x7f")
    newer = peer.wait(lambda message: message["type"] == "state" and message["state"] == "idle"
                      and message["empty"] and message["editorrevision"] > state["editorrevision"], mark)
    assert newer["editorrevision"] > state["editorrevision"]
    requestid = submit(peer, hello, epoch, state, "obsolete")
    assert ack(peer, requestid)["reason"] == "stale"
    assert driver.app.prompt.buffer.text == "" and not server.requests


def test_partial_paste_help_and_missing_credentials_are_not_ready(integrated):
    driver, _, peer, hello, epoch, server = integrated
    sid = driver.app.dir.name
    state = ready(peer, sid)
    mark = peer.mark()
    driver.send("\x1b[200~human paste")
    wait_until(lambda: driver.inp.vt100_parser._in_bracketed_paste, what="partial paste")
    blocked = peer.wait(lambda message: message["type"] == "state" and message["state"] == "attention", mark)
    requestid = submit(peer, hello, epoch, blocked, "must not run")
    assert ack(peer, requestid)["reason"] == "not-ready"
    driver.send("\x1b[201~")
    wait_until(lambda: driver.app.prompt.buffer.text == "human paste", what="completed paste")
    driver.send("\x15")
    wait_until(lambda: driver.app.prompt.buffer.text == "", what="cleared paste")
    driver.send("?")
    wait_until(lambda: driver.app.prompt.help, what="help panel")
    mark = peer.mark()
    blocked = peer.wait(lambda message: message["type"] == "state" and message["state"] == "attention", mark)
    requestid = submit(peer, hello, epoch, blocked, "still blocked")
    assert ack(peer, requestid)["reason"] == "not-ready"
    driver.send("\x1b")
    wait_until(lambda: not driver.app.prompt.help, what="closed help")
    ready(peer, sid, mark)

    driver.app.agent.cfg.update(api_base="https://api.openai.com/v1", auth="auto")
    mark = peer.mark()
    blocked = peer.wait(lambda message: message["type"] == "state" and message["state"] == "attention", mark)
    requestid = submit(peer, hello, epoch, blocked, "not signed in")
    assert ack(peer, requestid)["reason"] == "not-ready"
    driver.app.agent.cfg["api_base"] = server.url
    assert not server.requests and state["sessionid"] == sid


def test_incomplete_paste_prefix_prevents_acceptance(integrated):
    driver, _, peer, hello, epoch, server = integrated
    state = ready(peer, driver.app.dir.name)
    driver.app.prompt.app.ttimeoutlen = 2
    driver.send("\x1b[20")
    parser = driver.inp.vt100_parser
    wait_until(lambda: bool(parser.pending), what="partial escape")
    requestid = submit(peer, hello, epoch, state, "do not steal paste")
    assert ack(peer, requestid)["status"] == "refused"
    driver.send("0~preserved paste\x1b[201~")
    wait_until(lambda: driver.app.prompt.buffer.text == "preserved paste", what="completed paste")
    assert not server.requests


def test_external_turn_lock_prevents_ready_and_submit(integrated):
    import fcntl

    driver, _, peer, hello, epoch, server = integrated
    sid = driver.app.dir.name
    ready(peer, sid)
    fd = os.open(driver.app.dir / ".state" / "session.lock", os.O_RDWR)
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        mark = peer.mark()
        busy = peer.wait(lambda message: message["type"] == "state" and message["state"] == "busy", mark)
        requestid = submit(peer, hello, epoch, busy, "not while locked")
        assert ack(peer, requestid)["reason"] == "not-ready"
        assert not server.requests
    finally:
        os.close(fd)
    ready(peer, sid, mark)


def test_queued_request_expires_on_the_ui_loop(integrated):
    driver, bridge, peer, hello, epoch, server = integrated
    state = ready(peer, driver.app.dir.name)
    entered, release = threading.Event(), threading.Event()

    def stall():
        entered.set()
        release.wait(5)

    driver.app.prompt.app.loop.call_soon_threadsafe(stall)
    assert entered.wait(5)
    try:
        requestid = submit(peer, hello, epoch, state, "too late", ttl=30)
        wait_until(lambda: bridge.pending is not None, what="queued request")
        time.sleep(0.08)
    finally:
        release.set()
    assert ack(peer, requestid)["reason"] == "expired"
    assert not server.requests and driver.app.turns_started == 0


def test_inflight_duplicate_waits_for_the_original_outcome(integrated):
    driver, bridge, peer, hello, epoch, server = integrated
    state = ready(peer, driver.app.dir.name)
    entered, release = threading.Event(), threading.Event()

    def stall():
        entered.set()
        release.wait(5)

    driver.app.prompt.app.loop.call_soon_threadsafe(stall)
    assert entered.wait(5)
    try:
        requestid = submit(peer, hello, epoch, state, "only once")
        wait_until(lambda: bridge.pending is not None, what="queued request")
        submit(peer, hello, epoch, state, "only once", requestid=requestid)
    finally:
        release.set()
    assert ack(peer, requestid)["status"] == "accepted"
    wait_until(lambda: len(server.requests) == 1, what="fake model request")
    driver.wait_idle()
    assert driver.app.turns_started == 1


def test_request_capacity_never_reenables_an_accepted_id(integrated, monkeypatch):
    driver, _, peer, hello, epoch, server = integrated
    monkeypatch.setattr(qterm_bridge, "MAX_REQUESTS", 2)
    state = ready(peer, driver.app.dir.name)
    first = submit(peer, hello, epoch, state, "once")
    assert ack(peer, first)["status"] == "accepted"
    wait_until(lambda: len(server.requests) == 1, what="fake model request")
    driver.wait_idle()
    current = ready(peer, driver.app.dir.name)
    second = submit(peer, hello, epoch, current, "/blocked")
    assert ack(peer, second)["reason"] == "commands-not-supported"
    third = submit(peer, hello, epoch, current, "over capacity")
    assert ack(peer, third)["reason"] == "capacity"
    mark = peer.mark()
    submit(peer, hello, epoch, current, "once", requestid=first)
    assert ack(peer, first, mark)["status"] == "accepted"
    assert len(server.requests) == 1 and driver.app.turns_started == 1


def test_deadline_is_rechecked_after_editor_exit_before_start_turn(integrated, monkeypatch):
    driver, bridge, peer, hello, epoch, server = integrated
    state = ready(peer, driver.app.dir.name)
    entered, release = threading.Event(), threading.Event()
    original = bridge.dispatch

    def delayed(host):
        entered.set()
        release.wait(5)
        original(host)

    monkeypatch.setattr(bridge, "dispatch", delayed)
    requestid = submit(peer, hello, epoch, state, "expired before turn", ttl=200)
    assert entered.wait(5)
    try:
        time.sleep(0.25)
    finally:
        release.set()
    assert ack(peer, requestid)["reason"] == "expired"
    assert not server.requests and driver.app.turns_started == 0


def test_disconnect_after_editor_exit_cannot_execute_the_claim(integrated, monkeypatch):
    driver, bridge, peer, hello, epoch, server = integrated
    state = ready(peer, driver.app.dir.name)
    entered, release = threading.Event(), threading.Event()
    original = bridge.dispatch

    def delayed(host):
        entered.set()
        release.wait(5)
        original(host)

    monkeypatch.setattr(bridge, "dispatch", delayed)
    submit(peer, hello, epoch, state, "must not run")
    assert entered.wait(5)
    try:
        peer.close()
        wait_until(lambda: bridge.closed, what="bridge disconnect")
    finally:
        release.set()
    wait_until(lambda: driver.app.prompt.app.is_running, what="editor returns")
    assert not server.requests and driver.app.turns_started == 0


def test_exception_after_turn_start_is_uncertain_not_refused(integrated, monkeypatch):
    driver, bridge, peer, hello, epoch, server = integrated
    state = ready(peer, driver.app.dir.name)
    original = driver.app.start_turn

    def started_then_error(text, images):
        original(text, images)
        raise RuntimeError("outcome is uncertain")

    monkeypatch.setattr(driver.app, "start_turn", started_then_error)
    requestid = submit(peer, hello, epoch, state, "may have started")
    wait_until(lambda: bridge.closed, what="uncertain bridge disconnect")
    wait_until(lambda: len(server.requests) == 1, what="started turn")
    driver.wait_idle()
    assert not any(message.get("type") == "ack" and message.get("requestid") == requestid
                   for message in peer.messages)
    monkeypatch.setattr(driver.app, "start_turn", original)
    driver.turn("human after uncertainty")
    assert len(server.requests) == 2


def test_busy_and_queued_human_work_are_not_submitted_or_lost(integrated):
    driver, _, peer, hello, epoch, server = integrated
    entered, release = threading.Event(), threading.Event()

    def response(_):
        entered.set()
        release.wait(8)
        return [say("stopped")]

    server.script[0] = response
    sid = driver.app.dir.name
    ready(peer, sid)
    driver.send("human running\r")
    assert entered.wait(5)
    try:
        wait_until(lambda: driver.app.busy, what="running turn")
        driver.send("human queued\r")
        wait_until(lambda: bool(driver.app.queued), what="queued human text")
        mark = peer.mark()
        busy = peer.wait(lambda message: message["type"] == "state" and message["state"] == "busy", mark)
        requestid = submit(peer, hello, epoch, busy, "must not join queue")
        assert ack(peer, requestid)["reason"] == "not-ready"
        assert driver.app.queued == ["human queued"]
        driver.send("\x03")
        wait_until(lambda: driver.app.stopping or not driver.app.busy, what="interruption")
    finally:
        release.set()
    wait_until(lambda: not driver.app.busy, what="interrupted turn ends")
    wait_until(lambda: "human queued" in driver.app.prompt.buffer.text, what="restored human text")
    assert len(server.requests) == 1 and driver.app.turns_started == 1


def test_disconnect_discards_a_queued_callback_but_human_input_still_works(integrated):
    driver, bridge, peer, hello, epoch, server = integrated
    state = ready(peer, driver.app.dir.name)
    entered, release = threading.Event(), threading.Event()

    def stall():
        entered.set()
        release.wait(5)

    driver.app.prompt.app.loop.call_soon_threadsafe(stall)
    assert entered.wait(5)
    try:
        submit(peer, hello, epoch, state, "never replay")
        wait_until(lambda: bridge.pending is not None, what="queued request")
        peer.close()
        wait_until(lambda: bridge.closed, what="bridge disconnect")
    finally:
        release.set()
    driver.turn("human after disconnect")
    assert driver.app.turns_started == 1 and len(server.requests) == 1
    assert server.requests[0]["input"][-1]["content"][0]["text"].endswith("human after disconnect")


def test_malformed_bridge_frame_disconnects_without_breaking_human_input(integrated, capsys):
    driver, bridge, peer, _, _, server = integrated
    ready(peer, driver.app.dir.name)
    peer.sock.sendall(b'{"type":"submit","version":1,"version":1}\n')
    wait_until(lambda: bridge.closed, what="malformed bridge disconnect")
    driver.turn("human still works")
    assert len(server.requests) == 1
    assert "private helper diagnostic" not in capsys.readouterr().err


def test_session_switches_publish_generation_and_saved_workdir(integrated, tmp_path, monkeypatch):
    driver, _, peer, _, _, server = integrated
    old = driver.app.dir
    other = tmp_path / "other"
    other.mkdir()
    target = session.create(other, interactive=True)
    other_agent = Agent(target)
    other_agent.start()
    other_agent.submit("other conversation")
    assert len(server.requests) == 1

    driver.turn("human first")
    old_state = ready(peer, old.name)
    mark = peer.mark()
    driver.send("/fork\r")
    wait_until(lambda: driver.app.dir != old, what="forked session")
    forked = driver.app.dir
    switching = peer.wait(lambda message: message["type"] == "state" and message["state"] == "switching", mark)
    fork_state = ready(peer, forked.name, mark)
    assert switching["sequence"] < fork_state["sequence"]
    assert fork_state["sessiongeneration"] == old_state["sessiongeneration"] + 1
    assert fork_state["cwd"] == str(tmp_path.resolve())

    mark = peer.mark()
    driver.send("/new\r")
    wait_until(lambda: driver.app.dir != forked, what="new session")
    fresh = driver.app.dir
    new_state = ready(peer, fresh.name, mark)
    assert new_state["sessiongeneration"] == fork_state["sessiongeneration"] + 1
    assert peer.wait(lambda message: message["type"] == "state" and message["state"] == "switching",
                     mark)["sequence"] < new_state["sequence"]

    def choose(title, rows, **kwargs):
        if "every folder" not in title:
            return ("all", None)
        found = [item for item in session.all_sessions() if item["path"] != driver.app.dir]
        return next(index for index, item in enumerate(found) if item["path"] == target)

    monkeypatch.setattr(driver.app, "select", choose)
    mark = peer.mark()
    driver.send("/resume\r")
    wait_until(lambda: driver.app.dir == target and driver.app.cwd == other, what="resumed other folder")
    resumed = ready(peer, target.name, mark)
    assert resumed["cwd"] == str(other.resolve())
    assert resumed["sessiongeneration"] == new_state["sessiongeneration"] + 1
    assert peer.wait(lambda message: message["type"] == "state" and message["state"] == "switching",
                     mark)["sequence"] < resumed["sequence"]
    record = qterm_recovery.query(driver.app.recovery.lineageid)
    assert (record["sessionid"], record["cwd"], record["sessiongeneration"]) == (
        target.name, str(other.resolve()), resumed["sessiongeneration"])
    released = qterm_bridge.SessionLease(old)
    released.close()


def test_same_folder_sessions_have_distinct_private_bindings(integrated, tmp_path, monkeypatch):
    first, _, peer1, hello1, epoch1, server = integrated
    peer2 = Peer()
    install_helper(tmp_path, monkeypatch, peer2)
    directory = session.create(tmp_path, interactive=True)
    bridge2 = qterm_bridge.Bridge.start(tmp_path)
    assert bridge2 is not None
    hello2, epoch2 = connect(peer2)
    lease2 = qterm_bridge.SessionLease(directory)
    second = Driver(directory, tmp_path, bridge=bridge2, lease=lease2, lease_sessions=True)
    try:
        state1, state2 = ready(peer1, first.app.dir.name), ready(peer2, directory.name)
        assert hello1["launchid"] != hello2["launchid"]
        assert state1["sessionid"] != state2["sessionid"] and state1["cwd"] == state2["cwd"]
        requestid = submit(peer1, hello1, epoch1, state2, "wrong target")
        assert ack(peer1, requestid)["reason"] == "stale"
        requestid = submit(peer1, hello1, epoch1, state1, "only the first")
        assert ack(peer1, requestid)["status"] == "accepted"
        wait_until(lambda: len(server.requests) == 1, what="one fake model request")
        first.wait_idle()
        assert first.app.turns_started == 1 and second.app.turns_started == 0
        assert bridge2.connected and epoch2 != epoch1
    finally:
        second.quit()
        second.app.close_lease()
        bridge2.close()
        peer2.close()


def test_bridge_starts_before_trust_and_cannot_submit(tmp_path, isolated_home, monkeypatch):
    peer = Peer()
    install_helper(tmp_path, monkeypatch, peer)
    env = environment(tmp_path, isolated_home, QTERM="1", QTERM_TEST_BRIDGE_PORT=str(peer.port),
                      PATH=os.environ["PATH"])
    terminal = Pty([], tmp_path, env)
    try:
        hello, epoch = connect(peer)
        state = peer.wait(lambda message: message["type"] == "state")
        assert state["sessionid"] == "" and state["sessiongeneration"] == 0 and not state["empty"]
        terminal.wait_for("Do you trust the files in this folder?")
        requestid = submit(peer, hello, epoch, state, "not during trust")
        assert ack(peer, requestid)["reason"] == "not-ready"
        assert not (isolated_home / "sessions").exists()
        terminal.send("\x1b")
        assert terminal.wait_exit() == 0
    finally:
        terminal.close()
        peer.close()


def test_bridge_thread_start_failure_reaps_its_helper(tmp_path, monkeypatch):
    peer = Peer()
    install_helper(tmp_path, monkeypatch, peer)
    original_start, original_popen = threading.Thread.start, qterm_bridge.subprocess.Popen
    processes = []

    def tracked_popen(*args, **kwargs):
        process = original_popen(*args, **kwargs)
        processes.append(process)
        return process

    def failed_start(thread):
        if thread.name == "freehand-qterm-stderr":
            raise RuntimeError("thread unavailable")
        return original_start(thread)

    monkeypatch.setattr(qterm_bridge.subprocess, "Popen", tracked_popen)
    monkeypatch.setattr(threading.Thread, "start", failed_start)
    try:
        assert qterm_bridge.Bridge.start(tmp_path) is None
        assert len(processes) == 1 and processes[0].poll() is not None
    finally:
        peer.close()


def test_missing_qsh_leaves_the_interactive_cli_usable(tmp_path, isolated_home, monkeypatch):
    import shutil

    monkeypatch.setenv("QTERM", "1")
    server = FakeResponses([[say("offline fake reply")]])
    session.save_setting("api_base", server.url)
    session.save_setting("session_titles", "off")
    session.set_trust(tmp_path, True)
    path = "/usr/bin:/bin"
    assert shutil.which("qsh", path=path) is None
    env = environment(tmp_path, isolated_home, QTERM="1", PATH=path)
    terminal = Pty([], tmp_path, env)
    try:
        terminal.wait_for("Ask anything")
        terminal.send("human without qsh\r")
        wait_until(lambda: len(server.requests) >= 1, what="fake model request")
        terminal.wait_for("offline fake reply")
        wait_until(lambda: terminal.text.rfind("Ask anything") > terminal.text.rfind("offline fake reply"),
                   what="native idle editor")
        terminal.send("\x04")
        assert terminal.wait_exit() == 0
    finally:
        terminal.close()
        server.close()
