"""Offline and fake-provider checks for Qterm's durable recovery fence."""
from __future__ import annotations

import base64
import contextlib
import io
import json
import multiprocessing
import os
import threading
import time
import uuid

import pytest

from fake_providers import FakeChat
from fakes import FakeResponses, say
from pty_driver import Pty, environment
from repl_driver import Driver, wait_until
from test_qterm_bridge import Peer, ack, connect, install_helper, ready, session_tree, submit
from freehand import cli, qterm_bridge, qterm_recovery, session
from freehand.runtime.agent import Agent


def encode(value):
    raw = json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def expectation(record):
    return {key: record[key] for key in qterm_recovery.TUPLE_KEYS}


def bootstrap_writer(barrier, release, results, cwd, sessionid):
    recovery = None
    try:
        barrier.wait(15)
        recovery = qterm_recovery.Recovery.new()
        if not recovery.initial(1, sessionid, cwd):
            raise RuntimeError("initial record unavailable")
        results.put(("writer", recovery.lineageid, recovery.homeid))
        release.wait(20)
    except Exception as exc:
        results.put(("error", repr(exc)))
    finally:
        if recovery is not None:
            recovery.close()


def bootstrap_reader(barrier, release, seen, results):
    try:
        barrier.wait(15)
        while not release.is_set():
            directory = None
            try:
                directory = qterm_recovery._Directory(False)
                directory.homeid(False)
                seen.set()
            except FileNotFoundError:
                pass
            finally:
                if directory is not None:
                    directory.close()
            time.sleep(0.001)
        results.put(("reader", seen.is_set()))
    except Exception as exc:
        results.put(("error", repr(exc)))


@pytest.fixture
def journal(tmp_path, monkeypatch):
    monkeypatch.setenv("QTERM_JWT", "never-store-this-credential")
    directory = session.create(tmp_path, interactive=True)
    recovery = qterm_recovery.Recovery.new()
    assert recovery.initial(1, directory.name, str(tmp_path.resolve()))
    try:
        yield recovery, directory
    finally:
        recovery.close()


@pytest.fixture
def connected(tmp_path, monkeypatch):
    peer = Peer()
    install_helper(tmp_path, monkeypatch, peer)
    server = FakeResponses([[say("fake reply")]] * 8)
    session.save_setting("api_base", server.url)
    session.save_setting("session_titles", "off")
    directory = session.create(tmp_path, interactive=True)
    recovery = qterm_recovery.Recovery.new()
    bridge = qterm_bridge.Bridge.start(tmp_path, recovery)
    assert bridge is not None
    hello, epoch = connect(peer)
    lease = qterm_bridge.SessionLease(directory)
    driver = Driver(directory, tmp_path, bridge=bridge, lease=lease, lease_sessions=True, recovery=recovery)
    try:
        yield driver, recovery, bridge, peer, hello, epoch, server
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


def test_missing_query_is_offline_and_creates_nothing(isolated_home, capsys):
    assert not isolated_home.exists()
    assert cli.main(["--qterm-resume-state", str(uuid.uuid4())]) == 2
    assert not isolated_home.exists()
    assert not capsys.readouterr().out


@pytest.mark.parametrize("same_connection", [True, False])
def test_fresh_chat_profile_uses_current_or_human_selected_model(tmp_path, isolated_home, monkeypatch, same_connection):
    server, peer = FakeChat([{"content": "fresh profile reply"}]), Peer()
    session.write_settings({"provider": "openai-chat", "api_base": server.url if same_connection else "http://old",
                            "api_key_env": "TEST_FREEHAND_KEY", "auth": "none", "model": "configured-model",
                            "session_titles": "off"})
    session.set_trust(tmp_path, True)
    install_helper(tmp_path, monkeypatch, peer)
    env = environment(tmp_path, isolated_home, QTERM="1", QTERM_TEST_BRIDGE_PORT=str(peer.port),
                      TEST_FREEHAND_KEY="fake-key", PATH=os.environ["PATH"])
    terminal = Pty(["--provider", "openai-chat", "--api-base", server.url,
                    "--api-key-env", "TEST_FREEHAND_KEY"], tmp_path, env)
    try:
        hello, epoch = connect(peer)
        if not same_connection:
            terminal.wait_for("Model for this connection")
            state = peer.wait(lambda item: item.get("type") == "state" and item["sessionid"] == "")
            requestid = submit(peer, hello, epoch, state, "not during model selection")
            assert ack(peer, requestid)["reason"] == "not-ready"
            assert not (isolated_home / "sessions").exists()
            terminal.send("human-selected-model\r")
        state = peer.wait(lambda item: item.get("type") == "state" and item.get("state") == "idle"
                          and item["empty"] and item["sessionid"])
        terminal.send("fresh profile message\r")
        wait_until(lambda: bool(server.requests), what="fake chat request")
        terminal.wait_for("fresh profile reply")
        expected = "configured-model" if same_connection else "human-selected-model"
        assert server.requests[0]["model"] == expected
        assert server.paths[0].endswith("/chat/completions")
        config = json.loads((isolated_home / "sessions" / state["sessionid"] / "config.json").read_text())
        assert (config["provider"], config["api_base"], config["model"]) == ("openai-chat", server.url, expected)
        peer.wait(lambda item: item.get("type") == "state" and item.get("state") == "idle"
                  and item["sessionid"] == state["sessionid"] and item["editorrevision"] > state["editorrevision"])
        terminal.send("\x04")
        assert terminal.wait_exit() == 0
    finally:
        terminal.close()
        peer.close()
        server.close()


def test_fresh_chat_model_prompt_cancels_without_creating_a_session(tmp_path, isolated_home):
    session.write_settings({"provider": "openai-chat", "api_base": "http://example.invalid", "auth": "none"})
    env = environment(tmp_path, isolated_home, QTERM="1", PATH="/usr/bin:/bin")
    terminal = Pty(["--provider", "openai-chat", "--api-base", "http://example.invalid"], tmp_path, env)
    try:
        terminal.wait_for("Model for this connection")
        terminal.send("\r")
        assert terminal.wait_exit() == 0
        assert "No model selected" in terminal.text
        assert not (isolated_home / "sessions").exists()
    finally:
        terminal.close()


def test_non_qterm_chat_profile_still_requires_model(tmp_path, isolated_home, monkeypatch, capsys):
    monkeypatch.delenv("QTERM", raising=False)
    monkeypatch.chdir(tmp_path)
    assert cli.main(["--provider", "openai-chat", "--api-base", "http://example.invalid"]) == 2
    assert "--model" in capsys.readouterr().err
    assert not (isolated_home / "sessions").exists()


def test_record_query_and_nonblocking_lineage_lease(journal, isolated_home, capsys):
    recovery, directory = journal
    state = qterm_recovery.query(recovery.lineageid)
    assert state == {
        "version": 1, "lineageid": recovery.lineageid, "homeid": recovery.homeid,
        "sessiongeneration": 1, "sessionid": directory.name, "cwd": str(directory.parent.parent.parent.resolve()),
        "home": str(isolated_home.resolve()), "state": "stable", "live": True,
    }
    with pytest.raises(OSError):
        qterm_recovery.Recovery.restore(expectation(state))
    recovery.close()
    assert cli.main(["--qterm-resume-state", state["lineageid"]]) == 0
    assert json.loads(capsys.readouterr().out) == {**state, "live": False}
    contents = b"".join(path.read_bytes() for path in (isolated_home / qterm_recovery.RECOVERY_DIR).iterdir()
                        if path.is_file())
    assert b"never-store-this-credential" not in contents


def test_record_replacement_keeps_the_same_live_lease(journal, isolated_home):
    recovery, directory = journal
    folder = isolated_home / qterm_recovery.RECOVERY_DIR
    lock, record = folder / f"{recovery.lineageid}.lock", folder / f"{recovery.lineageid}.json"
    lock_inode, record_inode = lock.stat().st_ino, record.stat().st_ino
    cwd = str(directory.parent.parent.parent.resolve())
    recovery.switching(2, directory.name, cwd)
    assert lock.stat().st_ino == lock_inode
    assert record.stat().st_ino != record_inode
    assert qterm_recovery.query(recovery.lineageid)["live"]
    recovery.stable(2, directory.name, cwd)
    assert lock.stat().st_ino == lock_inode
    assert qterm_recovery.query(recovery.lineageid)["live"]


def test_replaced_lease_cannot_unlock_a_live_lineage(journal, isolated_home):
    recovery, directory = journal
    state = qterm_recovery.query(recovery.lineageid)
    folder = isolated_home / qterm_recovery.RECOVERY_DIR
    lock = folder / f"{recovery.lineageid}.lock"
    lock.rename(folder / f"{recovery.lineageid}.retired")
    lock.touch(mode=0o600)
    with pytest.raises(OSError):
        qterm_recovery.query(recovery.lineageid)
    with pytest.raises(OSError):
        qterm_recovery.Recovery.restore(expectation(state))
    with pytest.raises(OSError):
        recovery.switching(2, directory.name, state["cwd"])
    assert recovery.info() == {"recovery": False, "lineageid": "", "homeid": ""}


def test_switch_requires_the_next_generation(journal):
    recovery, directory = journal
    state = qterm_recovery.query(recovery.lineageid)
    with pytest.raises(OSError):
        recovery.switching(state["sessiongeneration"], directory.name, state["cwd"])
    assert qterm_recovery.query(recovery.lineageid) == state


@pytest.mark.parametrize("_iteration", range(6))
def test_concurrent_lineages_share_one_home_identity(tmp_path, _iteration):
    session.create(tmp_path, interactive=True)
    barrier = threading.Barrier(8)
    created, errors = [], []

    def create():
        try:
            barrier.wait(timeout=5)
            created.append(qterm_recovery.Recovery.new())
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=create) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    try:
        assert not errors and len(created) == 8
        assert len({item.homeid for item in created}) == 1
        assert len({item.lineageid for item in created}) == 8
    finally:
        for item in created:
            item.close()


def test_concurrent_process_bootstrap_has_one_private_identity_and_lock_free_reader(tmp_path, isolated_home):
    directory = session.create(tmp_path, interactive=True)
    context = multiprocessing.get_context("spawn")
    count = 8
    barrier = context.Barrier(count + 2)
    release, seen, results = context.Event(), context.Event(), context.Queue()
    processes = [context.Process(target=bootstrap_writer,
                                 args=(barrier, release, results, str(tmp_path.resolve()), directory.name))
                 for _ in range(count)]
    processes.append(context.Process(target=bootstrap_reader, args=(barrier, release, seen, results)))
    try:
        for process in processes:
            process.start()
        barrier.wait(15)
        writers = [results.get(timeout=15) for _ in range(count)]
        assert all(result[0] == "writer" for result in writers), writers
        assert len({result[1] for result in writers}) == count
        assert len({result[2] for result in writers}) == 1
        assert seen.wait(5)
        home = isolated_home / qterm_recovery.RECOVERY_DIR / qterm_recovery.HOME_FILE
        assert home.stat().st_nlink == 1
        assert all(qterm_recovery.query(lineage)["live"] for _, lineage, _ in writers)
    finally:
        release.set()
        for process in processes:
            process.join(10)
            if process.is_alive():
                process.terminate()
                process.join(5)
    assert all(process.exitcode == 0 for process in processes)
    assert results.get(timeout=5) == ("reader", True)
    results.close()


def test_query_does_not_wait_for_creation_lock_or_modify_storage(journal, isolated_home):
    recovery, _ = journal
    before = session_tree(isolated_home)
    outcome = []

    def read():
        outcome.append(qterm_recovery.query(recovery.lineageid))

    with qterm_recovery._creation_lock(recovery.directory):
        thread = threading.Thread(target=read)
        thread.start()
        thread.join(2)
        assert not thread.is_alive()
    assert len(outcome) == 1 and outcome[0]["live"]
    assert session_tree(isolated_home) == before


@pytest.mark.parametrize("damage", ["invalid", "mode", "symlink", "hardlink"])
def test_existing_unsafe_home_identity_is_never_replaced(tmp_path, isolated_home, damage):
    folder = isolated_home / qterm_recovery.RECOVERY_DIR
    folder.mkdir(mode=0o700, parents=True)
    identity = folder / qterm_recovery.HOME_FILE
    valid = json.dumps({"version": 1, "homeid": str(uuid.uuid4())})
    if damage == "symlink":
        target = tmp_path / "elsewhere.json"
        target.write_text(valid)
        target.chmod(0o600)
        identity.symlink_to(target)
    else:
        identity.write_text("invalid" if damage == "invalid" else valid)
        identity.chmod(0o644 if damage == "mode" else 0o600)
        if damage == "hardlink":
            os.link(identity, tmp_path / "another-link")
    before, data = identity.lstat(), identity.read_bytes()
    with pytest.raises(OSError):
        qterm_recovery.Recovery.new()
    after = identity.lstat()
    assert (after.st_ino, after.st_mode, after.st_nlink, after.st_mtime_ns) == (
        before.st_ino, before.st_mode, before.st_nlink, before.st_mtime_ns)
    assert identity.read_bytes() == data


def test_lease_token_survives_inode_change_but_detects_a_different_token(journal, isolated_home):
    recovery, _ = journal
    state = qterm_recovery.query(recovery.lineageid)
    folder = isolated_home / qterm_recovery.RECOVERY_DIR
    lock = folder / f"{recovery.lineageid}.lock"
    original_inode, data = lock.stat().st_ino, lock.read_bytes()
    recovery.close()
    replacement = folder / "replacement"
    replacement.write_bytes(data)
    replacement.chmod(0o600)
    os.replace(replacement, lock)
    assert lock.stat().st_ino != original_inode
    assert qterm_recovery.query(state["lineageid"]) == {**state, "live": False}
    restored = qterm_recovery.Recovery.restore(expectation(state))
    restored.close()
    lock.write_text(json.dumps({"version": 1, "token": "0" * 64}))
    with pytest.raises(OSError):
        qterm_recovery.query(state["lineageid"])
    with pytest.raises(OSError):
        qterm_recovery.Recovery.restore(expectation(state))


def test_query_ignores_invalid_global_settings_without_modifying_them(journal, isolated_home, capsys):
    recovery, _ = journal
    lineageid = recovery.lineageid
    recovery.close()
    settings = isolated_home / "config.json"
    settings.write_text("invalid json")
    before = session_tree(isolated_home)
    assert cli.main(["--qterm-resume-state", lineageid]) == 0
    assert json.loads(capsys.readouterr().out)["state"] == "stable"
    assert session_tree(isolated_home) == before


@pytest.mark.parametrize("damage", ["record-symlink", "lock-symlink", "home-symlink", "directory-symlink",
                                   "record-mode", "lock-mode", "home-mode", "directory-mode", "hardlink",
                                   "oversize", "version", "duplicate", "missing-lock", "nonregular-lock"])
def test_unsafe_recovery_query_refuses_without_writing(damage, journal, isolated_home, tmp_path, capsys):
    recovery, _ = journal
    lineageid = recovery.lineageid
    recovery.close()
    folder = isolated_home / qterm_recovery.RECOVERY_DIR
    record, lock, home = folder / f"{lineageid}.json", folder / f"{lineageid}.lock", folder / "home.json"
    if damage.endswith("-symlink"):
        target = {"record-symlink": record, "lock-symlink": lock, "home-symlink": home,
                  "directory-symlink": folder}[damage]
        moved = tmp_path / ("moved-" + damage)
        target.rename(moved)
        target.symlink_to(moved, target_is_directory=damage == "directory-symlink")
    elif damage.endswith("-mode"):
        target = {"record-mode": record, "lock-mode": lock, "home-mode": home, "directory-mode": folder}[damage]
        target.chmod(0o755 if target == folder else 0o644)
    elif damage == "hardlink":
        os.link(record, tmp_path / "hardlink")
    elif damage == "oversize":
        record.write_bytes(b" " * (qterm_recovery.MAX_RECORD + 1))
    elif damage == "version":
        data = json.loads(record.read_text())
        data["version"] = 2
        record.write_text(json.dumps(data))
    elif damage == "duplicate":
        record.write_text('{"version":1,"version":1}')
    elif damage == "missing-lock":
        lock.unlink()
    else:
        lock.unlink()
        os.mkfifo(lock, 0o600)
    before = session_tree(isolated_home)
    assert cli.main(["--qterm-resume-state", lineageid]) == 2
    assert not capsys.readouterr().out
    assert session_tree(isolated_home) == before


def test_query_rejects_symlinked_home(journal, isolated_home, tmp_path, monkeypatch):
    recovery, _ = journal
    lineageid = recovery.lineageid
    recovery.close()
    alias = tmp_path / "linked-home"
    alias.symlink_to(isolated_home, target_is_directory=True)
    monkeypatch.setenv("FREEHAND_HOME", str(alias))
    before = session_tree(isolated_home)
    with pytest.raises(OSError):
        qterm_recovery.query(lineageid)
    assert session_tree(isolated_home) == before


def test_query_rejects_record_owned_by_another_user(journal, isolated_home, monkeypatch):
    recovery, _ = journal
    lineageid = recovery.lineageid
    recovery.close()
    path = isolated_home / qterm_recovery.RECOVERY_DIR / f"{lineageid}.json"
    target, original = path.stat(), os.fstat

    def foreign_owner(fd):
        current = original(fd)
        if (current.st_dev, current.st_ino) == (target.st_dev, target.st_ino):
            fields = list(current)
            fields[4] = current.st_uid + 1
            return os.stat_result(fields)
        return current

    monkeypatch.setattr(qterm_recovery.os, "fstat", foreign_owner)
    with pytest.raises(OSError):
        qterm_recovery.query(lineageid)


@pytest.mark.parametrize("field", ["home", "homeid", "lineageid", "sessionid", "cwd", "sessiongeneration"])
def test_exact_expectation_mismatch_never_opens_or_creates_a_session(field, journal, tmp_path, isolated_home,
                                                                    monkeypatch):
    recovery, directory = journal
    state = qterm_recovery.query(recovery.lineageid)
    recovery.close()
    expected = expectation(state)
    if field in ("home", "cwd"):
        other = tmp_path / "other"
        other.mkdir(mode=0o700)
        expected[field] = str(other.resolve())
    elif field in ("homeid", "lineageid"):
        expected[field] = str(uuid.uuid4())
    elif field == "sessionid":
        expected[field] = directory.name[:-1] + ("0" if directory.name[-1] != "0" else "1")
    else:
        expected[field] += 1
    before = session_tree(isolated_home / "sessions")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("QTERM", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    assert cli.main(["--resume-exact", directory.name, "--qterm-expect", encode(expected)]) == 2
    assert session_tree(isolated_home / "sessions") == before


@pytest.mark.parametrize("bad", ["", "=", "e30=", "e30!", "e30", "////", "bmFu"])
def test_expectation_rejects_noncanonical_or_incomplete_encoding(bad):
    with pytest.raises(OSError):
        qterm_recovery.decode_expect(bad)


def test_expectation_rejects_extra_duplicate_and_nonfinite_fields(journal):
    recovery, _ = journal
    expected = expectation(qterm_recovery.query(recovery.lineageid))
    encoded = encode({**expected, "extra": True})
    duplicate = base64.urlsafe_b64encode(b'{"version":1,"version":1}').decode().rstrip("=")
    nonfinite = base64.urlsafe_b64encode(b'{"version":NaN}').decode().rstrip("=")
    for value in (encoded, duplicate, nonfinite):
        with pytest.raises(OSError):
            qterm_recovery.decode_expect(value)


def test_live_lineage_cannot_be_exact_opened(journal, tmp_path, isolated_home, monkeypatch):
    recovery, directory = journal
    expected = expectation(qterm_recovery.query(recovery.lineageid))
    before = session_tree(isolated_home / "sessions")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("QTERM", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    assert cli.main(["--resume-exact", directory.name, "--qterm-expect", encode(expected)]) == 2
    assert session_tree(isolated_home / "sessions") == before


def test_query_to_launch_race_and_switching_record_veto_old_target(journal, tmp_path, isolated_home, monkeypatch):
    recovery, first = journal
    old = expectation(qterm_recovery.query(recovery.lineageid))
    recovery.close()
    selected = session.create(tmp_path, interactive=True)
    writer = qterm_recovery.Recovery.restore(old)
    writer.switching(2, first.name, str(tmp_path.resolve()))
    interrupted = qterm_recovery.query(writer.lineageid)
    assert interrupted["state"] == "switching" and interrupted["sessionid"] == first.name
    writer.stable(2, selected.name, str(tmp_path.resolve()))
    writer.close()
    before = session_tree(isolated_home / "sessions")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("QTERM", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    assert cli.main(["--resume-exact", first.name, "--qterm-expect", encode(old)]) == 2
    assert session_tree(isolated_home / "sessions") == before
    assert qterm_recovery.query(old["lineageid"])["sessionid"] == selected.name


def test_durable_switch_precedes_mutation_and_matching_ipc(connected, monkeypatch):
    driver, recovery, _, peer, hello, _, _ = connected
    first = driver.app.dir
    current = ready(peer, first.name)
    assert hello["recovery"] and hello["lineageid"] == recovery.lineageid and hello["homeid"] == recovery.homeid
    assert current["recovery"] and current["lineageid"] == recovery.lineageid
    original = recovery._write
    switching_written, allow_switching = threading.Event(), threading.Event()
    stable_written, allow_stable = threading.Event(), threading.Event()

    def paused_write(state, generation, sessionid, cwd):
        original(state, generation, sessionid, cwd)
        if generation > 1 and state == "switching":
            switching_written.set()
            allow_switching.wait(5)
        elif generation > 1 and state == "stable":
            stable_written.set()
            allow_stable.wait(5)

    monkeypatch.setattr(recovery, "_write", paused_write)
    mark = peer.mark()
    driver.send("/new\r")
    try:
        assert switching_written.wait(5)
        state = qterm_recovery.query(recovery.lineageid)
        assert state["state"] == "switching" and state["sessionid"] == first.name
        assert driver.app.dir == first
        assert not any(item.get("state") == "switching" for item in peer.messages[mark:])
        allow_switching.set()
        assert stable_written.wait(5)
        state = qterm_recovery.query(recovery.lineageid)
        assert state["state"] == "stable" and state["sessionid"] != first.name
        assert driver.app.dir == first
        assert not any(item.get("sessionid") == state["sessionid"] for item in peer.messages[mark:])
    finally:
        allow_switching.set()
        allow_stable.set()
    wait_until(lambda: driver.app.dir.name == state["sessionid"], what="the new session")
    settled = ready(peer, state["sessionid"], mark)
    assert settled["sessiongeneration"] == state["sessiongeneration"] == current["sessiongeneration"] + 1


def test_switch_after_lost_helper_vetoes_old_binding_on_hangup(connected, tmp_path, isolated_home, monkeypatch):
    driver, recovery, bridge, peer, _, _, _ = connected
    first = driver.app.dir
    ready(peer, first.name)
    old = expectation(qterm_recovery.query(recovery.lineageid))
    peer.close()
    wait_until(lambda: bridge.closed, what="helper disconnect")
    driver.send("/new\r")
    wait_until(lambda: driver.app.dir != first, what="switch after helper loss")
    second = driver.app.dir
    current = qterm_recovery.query(recovery.lineageid)
    assert (current["state"], current["sessionid"], current["sessiongeneration"]) == ("stable", second.name, 2)
    driver.app.prompt.app.loop.call_soon_threadsafe(lambda: driver.app.prompt.app.exit(exception=EOFError()))
    driver.thread.join(10)
    assert driver.rc == 0
    driver.app.close_lease()
    recovery.close()
    assert qterm_recovery.query(old["lineageid"]) == {**current, "live": False}
    before = session_tree(isolated_home / "sessions")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("QTERM", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    assert cli.main(["--resume-exact", first.name, "--qterm-expect", encode(old)]) == 2
    assert session_tree(isolated_home / "sessions") == before


def test_shell_only_transcript_without_metadata_refuses_exact_recovery(connected, tmp_path, isolated_home, monkeypatch):
    driver, recovery, bridge, peer, hello, epoch, server = connected
    directory = driver.app.dir
    initial = ready(peer, directory.name)
    mark = peer.mark()
    driver.send("!printf shell-only-output\r")
    wait_until(lambda: (directory / "transcript.json").exists(), what="shell-only transcript")
    wait_until(lambda: driver.app.prompt.app.is_running, what="prompt after shell")
    assert not (directory / ".state" / "meta.json").exists()
    assert "shell-only-output" in (directory / "transcript.json").read_text()
    assert session.exact(directory.name, tmp_path) is None
    unavailable = peer.wait(lambda item: item.get("state") == "unknown" and not item["recovery"], mark)
    assert (unavailable["sessionid"], unavailable["cwd"], unavailable["sessiongeneration"]) == (
        directory.name, str(tmp_path.resolve()), initial["sessiongeneration"])
    assert unavailable["editorrevision"] > initial["editorrevision"] and not unavailable["empty"]
    assert unavailable["lineageid"] == unavailable["homeid"] == "" and bridge.connected
    requestid = submit(peer, hello, epoch, unavailable, "not while history is incomplete")
    refused = ack(peer, requestid)
    assert refused["status"] == "refused" and refused["reason"] in ("not-ready", "stale")
    state = qterm_recovery.query(recovery.lineageid)
    record = isolated_home / qterm_recovery.RECOVERY_DIR / f"{recovery.lineageid}.json"
    assert b"shell-only-output" not in record.read_bytes()
    driver.app.prompt.app.loop.call_soon_threadsafe(lambda: driver.app.prompt.app.exit(exception=EOFError()))
    driver.thread.join(10)
    driver.app.close_lease()
    recovery.close()
    before = session_tree(isolated_home / "sessions")
    record_before = record.read_bytes()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("QTERM", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    error = io.StringIO()
    with contextlib.redirect_stderr(error):
        assert cli.main(["--resume-exact", directory.name, "--qterm-expect", encode(expectation(state))]) == 2
    assert "The exact session is missing, invalid, or belongs to another directory." in error.getvalue()
    assert session_tree(isolated_home / "sessions") == before
    assert record.read_bytes() == record_before
    assert not server.requests


def test_shell_only_history_can_recover_live_sends_without_reviving_auto_restore(connected):
    driver, recovery, bridge, peer, _, _, server = connected
    directory = driver.app.dir
    initial = ready(peer, directory.name)
    mark = peer.mark()
    driver.send("!printf shell-only-output\r")
    unavailable = peer.wait(lambda item: item.get("state") == "unknown" and not item["recovery"], mark)
    assert unavailable["sessionid"] == directory.name
    mark = peer.mark()
    driver.turn("human makes a complete turn")
    restored = ready(peer, directory.name, mark)
    assert restored["sessiongeneration"] == initial["sessiongeneration"]
    assert restored["editorrevision"] > unavailable["editorrevision"] and not restored["recovery"]
    assert restored["lineageid"] == restored["homeid"] == "" and bridge.connected
    assert (directory / ".state" / "meta.json").exists() and len(server.requests) == 1
    assert qterm_recovery.query(recovery.lineageid)["state"] == "stable"


def test_new_session_after_incomplete_history_keeps_recovery_unavailable(connected):
    driver, recovery, bridge, peer, _, _, _ = connected
    directory = driver.app.dir
    initial = ready(peer, directory.name)
    mark = peer.mark()
    driver.send("!printf shell-only-output\r")
    unavailable = peer.wait(lambda item: item.get("state") == "unknown" and not item["recovery"], mark)
    mark = peer.mark()
    driver.send("/new\r")
    wait_until(lambda: driver.app.dir != directory, what="new session after incomplete history")
    switching = peer.wait(
        lambda item: item.get("state") == "switching" and item["sessiongeneration"] == 2, mark)
    current = ready(peer, driver.app.dir.name, mark)
    assert switching["sequence"] < current["sequence"] and current["editorrevision"] > unavailable["editorrevision"]
    assert current["sessiongeneration"] == initial["sessiongeneration"] + 1 and not current["recovery"]
    assert current["lineageid"] == current["homeid"] == "" and bridge.connected
    state = qterm_recovery.query(recovery.lineageid)
    assert (state["state"], state["sessionid"], state["sessiongeneration"]) == (
        "stable", driver.app.dir.name, current["sessiongeneration"])


def test_changed_session_identity_stays_unknown_with_last_verified_fence(connected):
    driver, _, bridge, peer, hello, epoch, server = connected
    directory = driver.app.dir
    initial = ready(peer, directory.name)
    path = directory / "session.json"
    original = path.read_bytes()
    changed = json.loads(original)
    changed["id"] = "not-the-session"
    mark = peer.mark()
    path.write_text(json.dumps(changed))
    unavailable = peer.wait(lambda item: item.get("state") == "unknown" and not item["recovery"], mark)
    assert (unavailable["sessionid"], unavailable["cwd"], unavailable["sessiongeneration"]) == (
        initial["sessionid"], initial["cwd"], initial["sessiongeneration"])
    assert unavailable["editorrevision"] > initial["editorrevision"] and bridge.connected
    requestid = submit(peer, hello, epoch, unavailable, "must not run")
    refused = ack(peer, requestid)
    assert refused["status"] == "refused" and refused["reason"] in ("not-ready", "stale") and not server.requests
    mark = peer.mark()
    path.write_bytes(original)
    restored = ready(peer, directory.name, mark)
    assert restored["editorrevision"] > unavailable["editorrevision"] and not restored["recovery"]


def test_initial_invalid_identity_never_invents_a_session_fence(tmp_path, monkeypatch):
    peer = Peer()
    install_helper(tmp_path, monkeypatch, peer)
    server = FakeResponses([[say("fake reply")]])
    session.save_setting("api_base", server.url)
    session.save_setting("session_titles", "off")
    directory = session.create(tmp_path, interactive=True)
    path = directory / "session.json"
    original = path.read_bytes()
    changed = json.loads(original)
    changed["id"] = "not-the-session"
    path.write_text(json.dumps(changed))
    recovery = qterm_recovery.Recovery.new()
    bridge = qterm_bridge.Bridge.start(tmp_path, recovery)
    assert bridge is not None
    _, _ = connect(peer)
    driver = Driver(directory, tmp_path, bridge=bridge, lease=qterm_bridge.SessionLease(directory),
                    lease_sessions=True, recovery=recovery)
    try:
        switching = peer.wait(lambda item: item.get("state") == "switching" and item["sessiongeneration"] == 1)
        assert switching["sessionid"] == switching["cwd"] == "" and not switching["recovery"] and bridge.connected
        mark = peer.mark()
        path.write_bytes(original)
        restored = ready(peer, directory.name, mark)
        assert not restored["recovery"] and restored["sessiongeneration"] == 1
        assert restored["editorrevision"] > switching["editorrevision"]
        driver.turn("human input still works")
        assert len(server.requests) == 1
    finally:
        driver.quit()
        driver.app.close_lease()
        bridge.close()
        recovery.close()
        peer.close()
        server.close()


def test_aborted_switch_restores_original_binding_with_new_generation(connected, monkeypatch):
    driver, recovery, _, peer, _, _, _ = connected
    first = driver.app.dir
    initial = ready(peer, first.name)

    def fail_create(*args, **kwargs):
        raise OSError("test creation failure")

    monkeypatch.setattr(session, "create", fail_create)
    mark = peer.mark()
    driver.send("/new\r")
    wait_until(lambda: "test creation failure" in driver.out, what="switch failure")
    restored = qterm_recovery.query(recovery.lineageid)
    assert (restored["state"], restored["sessionid"], restored["sessiongeneration"]) == (
        "stable", first.name, initial["sessiongeneration"] + 1)
    assert driver.app.dir == first
    assert ready(peer, first.name, mark)["sessiongeneration"] == restored["sessiongeneration"]


def test_unrecordable_session_and_failed_switch_remain_vetoed_until_valid_switch(connected, tmp_path, monkeypatch):
    driver, recovery, _, peer, hello, epoch, server = connected
    first = driver.app.dir
    initial = ready(peer, first.name)
    work = tmp_path / "linked-work"
    work.symlink_to(tmp_path, target_is_directory=True)
    unrecordable = session.create(work, interactive=True)
    valid = session.create(tmp_path, interactive=True)
    entries = [session.info(unrecordable)]
    monkeypatch.setattr(session, "for_cwd", lambda cwd: entries)
    monkeypatch.setattr(driver.app, "select", lambda *args, **kwargs: 0)

    mark = peer.mark()
    driver.send("/resume\r")
    wait_until(lambda: driver.app.dir == unrecordable and not driver.app.switching, what="unrecordable resume")
    veto = peer.wait(lambda item: item.get("state") == "switching" and item["sessiongeneration"] == 2, mark)
    record = qterm_recovery.query(recovery.lineageid)
    assert (record["state"], record["reason"], record["sessionid"], record["cwd"], record["sessiongeneration"]) == (
        "unrestorable", qterm_recovery.UNRESTORABLE_REASON, first.name, initial["cwd"], 2)
    assert not veto["sessionid"] and not veto["empty"] and veto["recovery"]
    assert (veto["lineageid"], veto["homeid"]) == (initial["lineageid"], initial["homeid"])
    requestid = submit(peer, hello, epoch, veto, "not while unrecordable")
    assert ack(peer, requestid)["status"] == "refused" and not server.requests
    driver.turn("human input in the unrecordable session")
    assert len(server.requests) == 1

    original_create = session.create

    def fail_create(*args, **kwargs):
        raise OSError("test creation failure")

    monkeypatch.setattr(session, "create", fail_create)
    mark = peer.mark()
    driver.send("/new\r")
    wait_until(lambda: "test creation failure" in driver.out, what="failed switch from unrecordable session")
    state = qterm_recovery.query(recovery.lineageid)
    assert (state["state"], state["sessionid"], state["sessiongeneration"]) == ("unrestorable", first.name, 3)
    assert driver.app.dir == unrecordable and not driver.app.switching
    failed = peer.wait(lambda item: item.get("state") == "switching" and item["sessiongeneration"] == 3, mark)
    assert not failed["sessionid"] and failed["recovery"]

    monkeypatch.setattr(session, "create", original_create)
    entries[:] = [session.info(valid)]
    mark = peer.mark()
    driver.send("/resume\r")
    wait_until(lambda: driver.app.dir == valid and not driver.app.switching, what="valid session after veto")
    current = ready(peer, valid.name, mark)
    state = qterm_recovery.query(recovery.lineageid)
    assert (state["state"], state["sessionid"], state["sessiongeneration"]) == ("stable", valid.name, 4)
    assert current["recovery"] and (current["lineageid"], current["homeid"]) == (
        initial["lineageid"], initial["homeid"])
    assert current["editorrevision"] > failed["editorrevision"]


@pytest.mark.parametrize("kind", ["malformed", "outside", "symlink"])
def test_invalid_target_refusal_does_not_block_a_later_valid_switch(connected, tmp_path, monkeypatch, kind):
    driver, recovery, _, peer, _, _, _ = connected
    first = driver.app.dir
    ready(peer, first.name)
    valid = session.create(tmp_path, interactive=True)
    outside = tmp_path / "outside" / valid.name
    outside.mkdir(parents=True)
    if kind == "malformed":
        target = valid.parent / "not-a-session-id"
        target.mkdir()
    elif kind == "outside":
        target = outside
    else:
        target = valid.parent / "20991231-235959-abcdef"
        target.symlink_to(outside, target_is_directory=True)
    entry = session.info(valid)
    entry["path"] = target
    entries = [entry]
    monkeypatch.setattr(session, "for_cwd", lambda cwd: entries)
    monkeypatch.setattr(driver.app, "select", lambda *args, **kwargs: 0)

    driver.send("/resume\r")
    wait_until(lambda: "session identity is malformed or outside the Freehand home" in driver.out,
               what="invalid session refusal")
    state = qterm_recovery.query(recovery.lineageid)
    assert (state["state"], state["sessionid"], state["sessiongeneration"]) == ("stable", first.name, 2)
    assert recovery.available and not driver.app.switching and driver.app.dir == first
    entries[:] = [session.info(valid)]
    mark = peer.mark()
    driver.send("/resume\r")
    wait_until(lambda: driver.app.dir == valid, what="valid resume after refusal")
    current = ready(peer, valid.name, mark)
    assert current["recovery"] and current["sessiongeneration"] == 3
    assert qterm_recovery.query(recovery.lineageid)["state"] == "stable"


def test_invalid_settle_does_not_poison_a_valid_settle(journal):
    recovery, directory = journal
    cwd = str(directory.parent.parent.parent.resolve())
    recovery.switching(2, directory.name, cwd)
    with pytest.raises(qterm_recovery.RecoveryIdentityError):
        recovery.stable(2, "not-an-id", cwd)
    assert recovery.available and qterm_recovery.query(recovery.lineageid)["state"] == "switching"
    recovery.stable(2, directory.name, cwd)
    assert qterm_recovery.query(recovery.lineageid)["state"] == "stable"


def test_unrestorable_query_is_veto_only_and_cannot_be_exact_restored(journal):
    recovery, directory = journal
    cwd = str(directory.parent.parent.parent.resolve())
    recovery.switching(2, directory.name, cwd)
    recovery.stable(2, "", "")
    state = qterm_recovery.query(recovery.lineageid)
    assert state["state"] == "unrestorable" and state["reason"] == qterm_recovery.UNRESTORABLE_REASON
    assert (state["sessionid"], state["cwd"], state["sessiongeneration"]) == (directory.name, cwd, 2)
    recovery.close()
    assert not qterm_recovery.query(state["lineageid"])["live"]
    with pytest.raises(OSError):
        qterm_recovery.Recovery.restore(expectation(state))


def test_unrecordable_switch_after_helper_loss_vetoes_old_binding(connected, tmp_path, isolated_home, monkeypatch):
    driver, recovery, bridge, peer, _, _, _ = connected
    first = driver.app.dir
    ready(peer, first.name)
    old = expectation(qterm_recovery.query(recovery.lineageid))
    work = tmp_path / "linked-work"
    work.symlink_to(tmp_path, target_is_directory=True)
    selected = session.create(work, interactive=True)
    monkeypatch.setattr(session, "for_cwd", lambda cwd: [session.info(selected)])
    monkeypatch.setattr(driver.app, "select", lambda *args, **kwargs: 0)
    peer.close()
    wait_until(lambda: bridge.closed, what="helper disconnect")
    driver.send("/resume\r")
    wait_until(lambda: driver.app.dir == selected and not driver.app.switching, what="offline unrecordable resume")
    driver.wait_idle()
    driver.app.prompt.app.loop.call_soon_threadsafe(lambda: driver.app.prompt.app.exit(exception=EOFError()))
    driver.thread.join(10)
    assert driver.rc == 0
    driver.app.close_lease()
    recovery.close()
    state = qterm_recovery.query(old["lineageid"])
    assert state["state"] == "unrestorable" and not state["live"] and state["sessiongeneration"] == 2
    record = isolated_home / qterm_recovery.RECOVERY_DIR / f"{old['lineageid']}.json"
    before, record_before = session_tree(isolated_home / "sessions"), record.read_bytes()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("QTERM", raising=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    assert cli.main(["--resume-exact", first.name, "--qterm-expect", encode(old)]) == 2
    assert session_tree(isolated_home / "sessions") == before and record.read_bytes() == record_before


@pytest.mark.parametrize("failure", ["busy", "interrupt", "resolve", "invalid-server", "unlock"])
def test_failed_resume_then_new_advances_generation_and_publishes_switching(connected, tmp_path, monkeypatch, failure):
    driver, recovery, _, peer, _, _, _ = connected
    first = driver.app.dir
    initial = ready(peer, first.name)
    target = session.create(tmp_path, interactive=True)
    target_agent = Agent(target)
    target_agent.start()
    target_agent.submit("earlier conversation")
    monkeypatch.setattr(driver.app, "select", lambda *args, **kwargs: 0)
    held = None
    if failure == "busy":
        held = qterm_bridge._lock_file(target / ".state" / "session.lock")
    elif failure == "interrupt":
        original = qterm_bridge.SessionLease

        def interrupted(directory):
            if directory == target:
                raise KeyboardInterrupt
            return original(directory)

        monkeypatch.setattr(qterm_bridge, "SessionLease", interrupted)
    elif failure == "resolve":
        original_resolve = type(target).resolve

        def failed_resolve(directory, *args, **kwargs):
            if directory == target:
                raise OSError("test path resolution failure")
            return original_resolve(directory, *args, **kwargs)

        monkeypatch.setattr(type(target), "resolve", failed_resolve)
    elif failure == "unlock":
        original_lock = qterm_bridge.locked_session

        @contextlib.contextmanager
        def failed_release(directory):
            with original_lock(directory):
                yield
            if directory == target:
                raise OSError("test startup lock release failure")

        monkeypatch.setattr(qterm_bridge, "locked_session", failed_release)
    else:
        path = target / "config.json"
        config = json.loads(path.read_text())
        config["api_base"] = "http://["
        path.write_text(json.dumps(config))
    try:
        mark = peer.mark()
        driver.send("/resume\r")
        failed_switch = peer.wait(
            lambda item: item.get("state") == "switching" and item["sessiongeneration"] == 2, mark)
        restored = peer.wait(lambda item: item.get("state") == "idle" and item.get("sessionid") == first.name
                             and item["sessiongeneration"] == 2, mark)
        assert failed_switch["sequence"] < restored["sequence"]
        assert not driver.app.switching and driver.app.dir == first
        record = qterm_recovery.query(recovery.lineageid)
        assert (record["state"], record["sessionid"], record["sessiongeneration"]) == (
            "stable", first.name, initial["sessiongeneration"] + 1)

        mark = peer.mark()
        driver.send("/new\r")
        wait_until(lambda: driver.app.dir != first, what="new session after failed resume")
        switched = peer.wait(
            lambda item: item.get("state") == "switching" and item["sessiongeneration"] == 3, mark)
        fresh = ready(peer, driver.app.dir.name, mark)
        assert switched["sequence"] < fresh["sequence"]
        assert fresh["sessiongeneration"] == record["sessiongeneration"] + 1
        record = qterm_recovery.query(recovery.lineageid)
        assert (record["state"], record["sessionid"], record["sessiongeneration"]) == (
            "stable", driver.app.dir.name, fresh["sessiongeneration"])
    finally:
        if held is not None:
            os.close(held)


@pytest.mark.parametrize("command,operation", [("/new", "create"), ("/fork", "fork")])
def test_interrupted_session_creation_cancels_switch_before_next(connected, monkeypatch, command, operation):
    driver, recovery, _, peer, _, _, _ = connected
    first = driver.app.dir
    if command == "/fork":
        driver.turn("conversation to fork")
    initial = ready(peer, first.name)
    original = getattr(session, operation)

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(session, operation, interrupted)
    mark = peer.mark()
    driver.send(command + "\r")
    switching = peer.wait(
        lambda item: item.get("state") == "switching" and item["sessiongeneration"] == 2, mark)
    restored = peer.wait(lambda item: item.get("state") == "idle" and item.get("sessionid") == first.name
                         and item["sessiongeneration"] == 2, mark)
    assert switching["sequence"] < restored["sequence"] and not driver.app.switching
    state = qterm_recovery.query(recovery.lineageid)
    assert (state["state"], state["sessionid"], state["sessiongeneration"]) == (
        "stable", first.name, initial["sessiongeneration"] + 1)

    monkeypatch.setattr(session, operation, original)
    mark = peer.mark()
    driver.send("/new\r")
    wait_until(lambda: driver.app.dir != first, what="new session after interrupted switch")
    switching = peer.wait(
        lambda item: item.get("state") == "switching" and item["sessiongeneration"] == 3, mark)
    fresh = ready(peer, driver.app.dir.name, mark)
    assert switching["sequence"] < fresh["sequence"]
    assert fresh["sessiongeneration"] == state["sessiongeneration"] + 1
    assert qterm_recovery.query(recovery.lineageid)["sessionid"] == driver.app.dir.name


def test_later_write_failure_refuses_switch_and_allows_retry(connected, monkeypatch):
    driver, recovery, _, peer, _, _, server = connected
    first = driver.app.dir
    initial = ready(peer, first.name)
    original = recovery._write
    failed = []

    def fail_switch(state, generation, sessionid, cwd):
        if state == "switching" and not failed:
            failed.append(True)
            raise OSError("write failed")
        return original(state, generation, sessionid, cwd)

    monkeypatch.setattr(recovery, "_write", fail_switch)
    mark = peer.mark()
    driver.send("/new\r")
    wait_until(lambda: "session switch refused" in driver.out, what="durable switch refusal")
    assert driver.app.dir == first and recovery.available and recovery.enforced
    assert qterm_recovery.query(recovery.lineageid)["state"] == "stable"
    assert ready(peer, first.name, mark)["sessiongeneration"] == initial["sessiongeneration"]
    driver.turn("human still works")
    assert len(server.requests) == 1
    mark = peer.mark()
    driver.send("/new\r")
    wait_until(lambda: driver.app.dir != first, what="retry after transient failure")
    current = ready(peer, driver.app.dir.name, mark)
    assert current["recovery"] and current["sessiongeneration"] == initial["sessiongeneration"] + 1
    assert qterm_recovery.query(recovery.lineageid)["sessionid"] == driver.app.dir.name


def test_stable_write_failure_leaves_switching_veto_and_no_new_session(connected, isolated_home, monkeypatch):
    driver, recovery, _, peer, _, _, _ = connected
    first = driver.app.dir
    ready(peer, first.name)
    original = recovery._write
    before = {item.name for item in (isolated_home / "sessions").iterdir()}

    def fail_stable(state, generation, sessionid, cwd):
        if state == "stable" and generation > 1:
            raise OSError("write failed")
        return original(state, generation, sessionid, cwd)

    monkeypatch.setattr(recovery, "_write", fail_stable)
    driver.send("/new\r")
    wait_until(lambda: "session switch refused" in driver.out, what="stable-write refusal")
    state = qterm_recovery.query(recovery.lineageid)
    assert (state["state"], state["sessionid"], state["sessiongeneration"]) == ("switching", first.name, 2)
    assert driver.app.dir == first and recovery.available and not driver.app.switching
    assert {item.name for item in (isolated_home / "sessions").iterdir()} == before
    monkeypatch.setattr(recovery, "_write", original)
    mark = peer.mark()
    driver.send("/new\r")
    wait_until(lambda: driver.app.dir != first, what="retry after failed settle")
    current = ready(peer, driver.app.dir.name, mark)
    assert current["sessiongeneration"] == 3 and current["recovery"]
    assert qterm_recovery.query(recovery.lineageid)["state"] == "stable"


def test_failed_abort_preserves_original_switch_error_and_can_heal(connected, monkeypatch):
    driver, recovery, _, peer, _, _, _ = connected
    first = driver.app.dir
    ready(peer, first.name)
    original_create, original_write = session.create, recovery._write

    def fail_create(*args, **kwargs):
        raise OSError("original creation error")

    def fail_settle(state, generation, sessionid, cwd):
        if state == "stable" and generation > 1:
            raise OSError("secondary settle error")
        return original_write(state, generation, sessionid, cwd)

    monkeypatch.setattr(session, "create", fail_create)
    monkeypatch.setattr(recovery, "_write", fail_settle)
    driver.send("/new\r")
    wait_until(lambda: "original creation error" in driver.out, what="original failure")
    state = qterm_recovery.query(recovery.lineageid)
    assert (state["state"], state["sessionid"], state["sessiongeneration"]) == ("switching", first.name, 2)
    assert driver.app.dir == first and not driver.app.switching
    assert "secondary settle error" not in driver.out
    driver.turn("human input survives the failure")
    monkeypatch.setattr(session, "create", original_create)
    monkeypatch.setattr(recovery, "_write", original_write)
    mark = peer.mark()
    driver.send("/new\r")
    wait_until(lambda: driver.app.dir != first, what="switch after failed abort")
    current = ready(peer, driver.app.dir.name, mark)
    assert current["recovery"] and current["sessiongeneration"] == 3
    assert qterm_recovery.query(recovery.lineageid)["state"] == "stable"


def test_error_after_session_adoption_keeps_the_committed_identity(connected, tmp_path, monkeypatch):
    driver, recovery, bridge, peer, _, _, _ = connected
    ready(peer, driver.app.dir.name)
    work = tmp_path / "other-work"
    work.mkdir()
    target = session.create(work, interactive=True)
    monkeypatch.setattr(session, "for_cwd", lambda cwd: [session.info(target)])
    monkeypatch.setattr(driver.app, "select", lambda *args, **kwargs: 0)
    original, failed = bridge.bind, []

    def fail_once(host, generation):
        if host.dir == target and not failed:
            failed.append(True)
            raise OSError("test post-commit failure")
        return original(host, generation)

    monkeypatch.setattr(bridge, "bind", fail_once)
    mark = peer.mark()
    driver.send("/resume\r")
    wait_until(lambda: "test post-commit failure" in driver.out, what="post-commit failure")
    current = ready(peer, target.name, mark)
    state = qterm_recovery.query(recovery.lineageid)
    assert (state["state"], state["sessionid"], state["cwd"], state["sessiongeneration"]) == (
        "stable", target.name, str(work.resolve()), 2)
    assert current["recovery"] and current["sessiongeneration"] == 2
    assert driver.app.dir == target and driver.app.cwd == work and not driver.app.switching
    mark = peer.mark()
    driver.send("/new\r")
    wait_until(lambda: driver.app.dir != target, what="new session after committed switch")
    assert ready(peer, driver.app.dir.name, mark)["sessiongeneration"] == 3


def test_failed_record_write_removes_owned_temporary_file(journal, isolated_home, monkeypatch):
    recovery, directory = journal

    def fail_write(fd, data):
        raise OSError("write failed")

    monkeypatch.setattr(qterm_recovery, "_write_all", fail_write)
    with pytest.raises(OSError):
        recovery.switching(2, directory.name, str(directory.parent.parent.parent.resolve()))
    folder = isolated_home / qterm_recovery.RECOVERY_DIR
    assert not list(folder.glob("*.tmp"))
    assert qterm_recovery.query(recovery.lineageid)["state"] == "stable"


def test_directory_fsync_failure_cannot_decrease_the_generation(journal, monkeypatch):
    recovery, directory = journal
    original, failed = os.fsync, []

    def fail_directory_once(fd):
        if fd == recovery.directory.fd and not failed:
            failed.append(None)
            raise OSError("fsync failed")
        return original(fd)

    monkeypatch.setattr(qterm_recovery.os, "fsync", fail_directory_once)
    cwd = str(directory.parent.parent.parent.resolve())
    with pytest.raises(OSError):
        recovery.switching(2, directory.name, cwd)
    assert qterm_recovery.query(recovery.lineageid)["sessiongeneration"] == 2
    recovery.ended(1, directory.name, cwd)
    state = qterm_recovery.query(recovery.lineageid)
    assert state["state"] == "ended" and state["sessiongeneration"] == 2


@pytest.mark.parametrize("stage", ["temporary", "directory"])
def test_write_ahead_fsync_failure_retries_the_same_generation(journal, monkeypatch, stage):
    recovery, directory = journal
    cwd = str(directory.parent.parent.parent.resolve())
    original, failed = os.fsync, []

    def fail_once(fd):
        desired = fd == recovery.directory.fd if stage == "directory" else fd != recovery.directory.fd
        if desired and not failed:
            failed.append(True)
            raise OSError("transient fsync failure")
        return original(fd)

    monkeypatch.setattr(qterm_recovery.os, "fsync", fail_once)
    with pytest.raises(OSError):
        recovery.switching(2, directory.name, cwd)
    assert recovery.available and recovery.enforced
    state = qterm_recovery.query(recovery.lineageid)
    assert state["state"] == ("switching" if stage == "directory" else "stable")
    recovery.switching(2, directory.name, cwd)
    recovery.stable(2, directory.name, cwd)
    state = qterm_recovery.query(recovery.lineageid)
    assert state["state"] == "stable" and state["sessiongeneration"] == 2


@pytest.mark.parametrize("persistent", [False, True])
def test_settle_directory_fsync_failure_restores_switching_veto(journal, tmp_path, monkeypatch, persistent):
    recovery, first = journal
    target = session.create(tmp_path, interactive=True)
    cwd = str(tmp_path.resolve())
    recovery.switching(2, first.name, cwd)
    original, failed = os.fsync, []

    def fail_directory(fd):
        if fd == recovery.directory.fd and (persistent or not failed):
            failed.append(True)
            raise OSError("directory fsync failed")
        return original(fd)

    monkeypatch.setattr(qterm_recovery.os, "fsync", fail_directory)
    with pytest.raises(OSError):
        recovery.stable(2, target.name, cwd)
    assert qterm_recovery.query(recovery.lineageid)["state"] == "switching"
    if persistent:
        with pytest.raises(OSError):
            recovery.abort(2)
        assert qterm_recovery.query(recovery.lineageid)["state"] == "switching"
    monkeypatch.setattr(qterm_recovery.os, "fsync", original)
    recovery.abort(2)
    state = qterm_recovery.query(recovery.lineageid)
    assert (state["state"], state["sessionid"], state["sessiongeneration"]) == ("stable", first.name, 2)


def test_ended_record_cannot_be_overwritten_by_late_writes(journal):
    recovery, directory = journal
    cwd = str(directory.parent.parent.parent.resolve())
    recovery.ended(1, directory.name, cwd)
    with pytest.raises(qterm_recovery.RecoveryIdentityError):
        recovery.switching(2, directory.name, cwd)
    with pytest.raises(qterm_recovery.RecoveryIdentityError):
        recovery._write("stable", 2, directory.name, cwd)
    recovery.ended(1, directory.name, cwd)
    assert qterm_recovery.query(recovery.lineageid)["state"] == "ended"


def test_startup_write_failure_disables_recovery_but_not_switching(tmp_path, monkeypatch):
    server = FakeResponses([[say("fake reply")]])
    session.save_setting("api_base", server.url)
    directory = session.create(tmp_path, interactive=True)
    recovery = qterm_recovery.Recovery.new()
    original = recovery._write

    def fail_first(state, generation, sessionid, cwd):
        if generation == 1:
            raise OSError("write failed")
        return original(state, generation, sessionid, cwd)

    monkeypatch.setattr(recovery, "_write", fail_first)
    driver = Driver(directory, tmp_path, recovery=recovery, lease_sessions=True)
    try:
        assert not recovery.available and not recovery.enforced
        driver.send("/new\r")
        wait_until(lambda: driver.app.dir != directory, what="ordinary switch with recovery unavailable")
        driver.turn("human still works")
        assert len(server.requests) == 1
    finally:
        driver.quit()
        driver.app.close_lease()
        recovery.close()
        server.close()


@pytest.mark.parametrize("keys", ["/quit\r", "/exit\r", "\x04", "\x03\x03"])
def test_only_deliberate_exit_marks_ended(connected, keys):
    driver, recovery, _, peer, _, _, _ = connected
    ready(peer, driver.app.dir.name)
    mark = peer.mark()
    driver.send(keys)
    driver.thread.join(10)
    assert driver.rc == 0
    assert qterm_recovery.query(recovery.lineageid)["state"] == "ended"
    assert peer.wait(lambda item: item.get("state") == "ended", mark)["recovery"]


def test_deliberate_exit_waits_for_turn_to_stop_and_save(connected, monkeypatch):
    driver, recovery, _, peer, _, _, server = connected
    ready(peer, driver.app.dir.name)
    entered, allow_reply = threading.Event(), threading.Event()
    original_write = recovery._write
    observed = []

    def response(_):
        entered.set()
        allow_reply.wait(10)
        return [say("reply after interruption")]

    def cancel():
        observed.append("cancel")
        allow_reply.set()

    def write(state, generation, sessionid, cwd):
        if state == "ended":
            assert driver.app.worker is not None and not driver.app.worker.is_alive()
            assert not driver.app.busy
            meta = json.loads((driver.app.dir / ".state" / "meta.json").read_text())
            assert meta["status"] != "running"
            observed.append(state)
        return original_write(state, generation, sessionid, cwd)

    server.script[0] = response
    monkeypatch.setattr(driver.app.agent, "cancel", cancel)
    monkeypatch.setattr(recovery, "_write", write)
    try:
        driver.send("start a busy turn\r")
        assert entered.wait(10)
        assert qterm_recovery.query(recovery.lineageid)["state"] == "stable"
        driver.send("/quit\r")
        driver.thread.join(20)
        assert driver.rc == 0 and observed == ["cancel", "ended"]
        assert qterm_recovery.query(recovery.lineageid)["state"] == "ended"
    finally:
        allow_reply.set()


def test_unrecordable_deliberate_exit_vetoes_restore_without_inventing_an_ipc_identity(connected, tmp_path,
                                                                                      monkeypatch):
    driver, recovery, bridge, peer, _, _, _ = connected
    first = driver.app.dir
    ready(peer, first.name)
    work = tmp_path / "linked-work"
    work.symlink_to(tmp_path, target_is_directory=True)
    selected = session.create(work, interactive=True)
    monkeypatch.setattr(session, "for_cwd", lambda cwd: [session.info(selected)])
    monkeypatch.setattr(driver.app, "select", lambda *args, **kwargs: 0)
    driver.send("/resume\r")
    wait_until(lambda: driver.app.dir == selected and not driver.app.switching, what="unrecordable resume")
    driver.wait_idle()
    mark = peer.mark()
    driver.send("/quit\r")
    driver.thread.join(10)
    assert driver.rc == 0
    state = qterm_recovery.query(recovery.lineageid)
    assert (state["state"], state["sessionid"], state["sessiongeneration"]) == ("ended", first.name, 2)
    final = peer.wait(lambda item: item.get("type") == "state" and item["editorrevision"] == bridge.revision, mark)
    assert final["state"] == "switching" and not final["sessionid"] and final["recovery"]
    assert not any(item.get("state") == "ended" for item in peer.messages[mark:])


def test_deleted_workdir_does_not_prevent_deliberate_exit(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    server = FakeResponses([[say("fake reply")]])
    session.save_setting("api_base", server.url)
    directory = session.create(work, interactive=True)
    recovery = qterm_recovery.Recovery.new()
    driver = Driver(directory, work, recovery=recovery, lease_sessions=True)
    try:
        before = qterm_recovery.query(recovery.lineageid)
        work.rmdir()
        driver.send("/quit\r")
        driver.thread.join(10)
        assert driver.rc == 0
        state = qterm_recovery.query(recovery.lineageid)
        assert (state["state"], state["sessionid"], state["cwd"]) == ("ended", directory.name, before["cwd"])
    finally:
        if driver.thread.is_alive():
            driver.quit()
        else:
            driver._pipe.__exit__(None, None, None)
        driver.app.close_lease()
        recovery.close()
        server.close()


def test_generic_eof_keeps_stable_record_and_does_not_send_ended(connected):
    driver, recovery, bridge, peer, _, _, _ = connected
    ready(peer, driver.app.dir.name)
    driver.app.prompt.app.loop.call_soon_threadsafe(lambda: driver.app.prompt.app.exit(exception=EOFError()))
    driver.thread.join(10)
    assert driver.rc == 0
    bridge.close()
    assert qterm_recovery.query(recovery.lineageid)["state"] == "stable"
    assert not any(item.get("state") == "ended" for item in peer.messages)


def test_failed_deliberate_exit_reports_error_without_claiming_ended(connected, monkeypatch, capsys):
    driver, recovery, _, peer, _, _, _ = connected
    ready(peer, driver.app.dir.name)
    original = recovery._write

    def fail_end(state, generation, sessionid, cwd):
        if state == "ended":
            raise OSError("write failed")
        return original(state, generation, sessionid, cwd)

    monkeypatch.setattr(recovery, "_write", fail_end)
    driver.send("/quit\r")
    driver.thread.join(10)
    assert driver.rc == 1 and not driver.thread.is_alive()
    assert "exit could not be recorded" in capsys.readouterr().err
    assert qterm_recovery.query(recovery.lineageid)["state"] == "stable"
    assert not any(item.get("state") == "ended" for item in peer.messages)


def test_exact_relaunch_reuses_lineage_and_generation_after_signal(tmp_path, isolated_home, monkeypatch):
    server = FakeResponses([[say("earlier reply")]])
    session.save_setting("api_base", server.url)
    session.save_setting("session_titles", "off")
    session.set_trust(tmp_path, True)
    directory = session.create(tmp_path, interactive=True)
    agent = Agent(directory)
    agent.start()
    agent.submit("earlier human turn")
    recovery = qterm_recovery.Recovery.new()
    assert recovery.initial(3, directory.name, str(tmp_path.resolve()))
    expected = expectation(qterm_recovery.query(recovery.lineageid))
    recovery.close()
    empty_path = tmp_path / "no-qsh"
    empty_path.mkdir()
    env = environment(tmp_path, isolated_home, QTERM="1", PATH=str(empty_path))
    processes = []
    try:
        for _ in range(2):
            terminal = Pty(["--provider", "openai-chat", "--api-base", server.url,
                            "--resume-exact", directory.name, "--qterm-expect", encode(expected)], tmp_path, env)
            processes.append(terminal)
            terminal.wait_for("Resumed")
            current = qterm_recovery.query(expected["lineageid"])
            assert current["live"] and current["state"] == "stable"
            assert expectation(current) == expected
            terminal.proc.terminate()
            terminal.proc.wait(timeout=10)
            assert qterm_recovery.query(expected["lineageid"]) == {**current, "live": False}
        assert len(server.requests) == 1
    finally:
        for terminal in processes:
            terminal.close()
        server.close()


def test_relaunch_hello_and_states_keep_lineage_but_use_new_launch_ids(tmp_path, isolated_home, monkeypatch):
    server = FakeResponses([[say("earlier reply")]])
    session.save_setting("api_base", server.url)
    session.save_setting("session_titles", "off")
    session.set_trust(tmp_path, True)
    directory = session.create(tmp_path, interactive=True)
    agent = Agent(directory)
    agent.start()
    agent.submit("earlier human turn")
    recovery = qterm_recovery.Recovery.new()
    assert recovery.initial(3, directory.name, str(tmp_path.resolve()))
    expected = expectation(qterm_recovery.query(recovery.lineageid))
    recovery.close()
    launches = []
    try:
        for _ in range(2):
            peer = Peer()
            install_helper(tmp_path, monkeypatch, peer)
            env = environment(tmp_path, isolated_home, QTERM="1", QTERM_TEST_BRIDGE_PORT=str(peer.port),
                              PATH=os.environ["PATH"])
            terminal = Pty(["--resume-exact", directory.name, "--qterm-expect", encode(expected)], tmp_path, env)
            try:
                hello, _ = connect(peer)
                state = ready(peer, directory.name)
                assert hello["recovery"] and state["recovery"]
                assert (hello["lineageid"], hello["homeid"]) == (expected["lineageid"], expected["homeid"])
                assert (state["lineageid"], state["homeid"], state["sessiongeneration"]) == (
                    expected["lineageid"], expected["homeid"], 3)
                launches.append(hello["launchid"])
                terminal.proc.terminate()
                terminal.proc.wait(timeout=10)
                assert qterm_recovery.query(expected["lineageid"])["state"] == "stable"
            finally:
                terminal.close()
                peer.close()
        assert launches[0] != launches[1] and len(server.requests) == 1
    finally:
        server.close()
