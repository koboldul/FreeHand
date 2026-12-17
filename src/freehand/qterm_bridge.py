"""Optional, private Qterm bridge for an interactive terminal."""
from __future__ import annotations

import json
import os
import queue
import select
import shutil
import stat
import subprocess
import sys
import threading
import time
import unicodedata
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

from freehand import qterm_recovery, session

VERSION = 1
MAX_FRAME = 128 * 1024
MAX_TEXT = MAX_FRAME - 1024
MAX_REQUESTS = 4096
MAX_LEDGER = 64
SUBMIT = object()


def in_qterm() -> bool:
    return os.environ.get("QTERM") == "1"


def _uuid(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        return str(uuid.UUID(value)) == value
    except ValueError:
        return False


def _lock_file(path: Path) -> int:
    if fcntl is None or path.parent.is_symlink():
        raise OSError("session locking is unavailable")
    path.parent.mkdir(mode=0o700, exist_ok=True)
    flags = (os.O_RDWR | os.O_CREAT | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_NONBLOCK", 0))
    fd = os.open(path, flags, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("session lock is not a regular file")
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        os.close(fd)
        raise
    return fd


class SessionLease:
    """Keep integrated interactive owners separate from the runtime's per-turn lock."""

    def __init__(self, directory: Path) -> None:
        self.lock = threading.RLock()
        self.fd: int | None = None
        self.directory_fd: int | None = None
        self.directory = directory.resolve(strict=True)
        self.path = self.directory / ".state" / "qterm-interactive.lock"
        try:
            # Keep a removed directory's inode pinned until this lease closes.
            flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
            self.directory_fd = os.open(self.directory, flags | getattr(os, "O_CLOEXEC", 0))
            self.directory_stat = os.fstat(self.directory_fd)
            if not stat.S_ISDIR(self.directory_stat.st_mode):
                raise OSError("session root is not a directory")
            self.fd = _lock_file(self.path)
            if not self.valid():
                raise OSError("session directory changed while locking")
        except BaseException as exc:
            self.close()
            if isinstance(exc, OSError):
                raise OSError("session already has an interactive owner or cannot be locked") from exc
            raise

    def valid(self) -> bool:
        with self.lock:
            if self.fd is None or self.directory_fd is None:
                return False
            try:
                directory, pinned = self.directory.lstat(), os.fstat(self.directory_fd)
                current, opened = self.path.lstat(), os.fstat(self.fd)
                return (stat.S_ISDIR(directory.st_mode) and os.path.samestat(directory, pinned)
                        and os.path.samestat(pinned, self.directory_stat) and stat.S_ISREG(current.st_mode)
                        and os.path.samestat(current, opened))
            except OSError:
                return False

    def close(self) -> None:
        with self.lock:
            fd, directory_fd = self.fd, self.directory_fd
            self.fd, self.directory_fd = None, None
            try:
                if fd is not None:
                    os.close(fd)
            finally:
                if directory_fd is not None:
                    os.close(directory_fd)


def session_available(directory: Path) -> bool:
    try:
        fd = _lock_file(directory / ".state" / "session.lock")
    except OSError:
        return False
    os.close(fd)
    return True


@contextmanager
def locked_session(directory: Path) -> Iterator[None]:
    try:
        fd = _lock_file(directory / ".state" / "session.lock")
    except OSError as exc:
        raise OSError("session is busy or cannot be locked") from exc
    try:
        yield
    finally:
        os.close(fd)


def _plain(text: Any) -> str:
    if not isinstance(text, str) or not text.strip():
        return "invalid"
    try:
        if len(text.encode("utf-8")) > MAX_TEXT:
            return "invalid"
    except UnicodeEncodeError:
        return "invalid"
    if any(unicodedata.category(char) == "Cc" and char not in "\n\t" for char in text):
        return "invalid"
    return "commands-not-supported" if text.lstrip().startswith(("!", "/")) else ""


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def _bad_constant(value: str) -> None:
    raise ValueError("invalid number")


@dataclass
class _Request:
    requestid: str
    sessionid: str
    generation: int
    revision: int
    text: str
    deadline: float
    read_epoch: int
    exit_revision: int = -1
    cwd: str = ""
    disk_signature: tuple[Any, ...] = ()


class Bridge:
    def __init__(self, process: subprocess.Popen[bytes], cwd: Path, launchid: str, argv0: Path,
                 recovery: qterm_recovery.Recovery | None = None) -> None:
        self.process = process
        self.recovery = recovery
        self.launchid = launchid
        self.nonce = str(uuid.uuid4())
        self.home = str(session.effective_home().resolve())
        self.lock = threading.RLock()
        self.outgoing: queue.Queue[bytes | None] = queue.Queue(maxsize=32)
        self.stop = threading.Event()
        self.writer_done = threading.Event()
        self.connected = False
        self.closed = False
        self.bridgeepoch = ""
        self.sequence = 0
        self.revision = 0
        self.generation = 0
        self.binding_generation = 0
        self.sessionid = ""
        self.cwd = ""
        self.recovery_suppressed = False
        self.state = "unknown"
        self.empty = False
        self.semantic: tuple[Any, ...] | None = None
        self.history_signature: tuple[Any, ...] | None = None
        self.history_valid = False
        self.history_directory: Path | None = None
        self.host: Any = None
        self.area: Any = None
        self.read_epoch = 0
        self.read_active = False
        self.loop: Any = None
        self.snapshot_pending = False
        self.snapshot_started = 0.0
        self.pending: _Request | None = None
        self.claimed: _Request | None = None
        self.outcomes: dict[str, tuple[str, str] | None] = {}
        self.ledger: deque[dict[str, str]] = deque(maxlen=MAX_LEDGER)
        self.outcome = ""
        hello = {"type": "hello", "version": VERSION, "launchid": launchid, "nonce": self.nonce,
                 "pid": os.getpid(), "executable": str(argv0.resolve()), "argv0": str(argv0.absolute()),
                 "cwd": str(cwd.resolve()), "home": self.home, "resumeexact": True,
                 "nativebridge": True, "idlesubmit": True, **self._recovery_info()}
        self._enqueue(hello)
        self.threads = [
            threading.Thread(target=self._write, name="freehand-qterm-write", daemon=True),
            threading.Thread(target=self._read, name="freehand-qterm-read", daemon=True),
            threading.Thread(target=self._drain_stderr, name="freehand-qterm-stderr", daemon=True),
            threading.Thread(target=self._heartbeat, name="freehand-qterm-heartbeat", daemon=True),
        ]
        started = []
        try:
            for thread in self.threads:
                thread.start()
                started.append(thread)
        except Exception:
            self.threads = started
            self.close()
            raise

    @classmethod
    def start(cls, cwd: Path, recovery: qterm_recovery.Recovery | None = None) -> "Bridge | None":
        if not in_qterm():
            return None
        launchid = os.environ.get("QTERM_FREEHAND_LAUNCH_ID") or str(uuid.uuid4())
        if not _uuid(launchid):
            return None
        command = sys.argv[0]
        argv0 = Path(shutil.which(command) or command)
        if not argv0.is_absolute():
            argv0 = cwd / argv0
        try:
            process = subprocess.Popen(["qsh", "freehand", "bridge"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, close_fds=True)
        except OSError:
            return None
        try:
            return cls(process, cwd, launchid, argv0, recovery)
        except Exception:
            cls._stop_process(process)
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except (OSError, ValueError):
                        pass
            return None

    def _enqueue(self, message: dict[str, Any]) -> bool:
        try:
            frame = (json.dumps(message, ensure_ascii=True, separators=(",", ":")) + "\n").encode("utf-8")
            if len(frame) > MAX_FRAME:
                raise ValueError("frame too large")
            self.outgoing.put_nowait(frame)
            return True
        except (ValueError, UnicodeEncodeError, queue.Full):
            self._disconnect()
            return False

    def _write(self) -> None:
        try:
            assert self.process.stdin is not None
            while True:
                frame = self.outgoing.get()
                if frame is None:
                    break
                self.process.stdin.write(frame)
                self.process.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            self._disconnect()
        finally:
            self.writer_done.set()

    def _drain_stderr(self) -> None:
        assert self.process.stderr is not None
        try:
            while self.process.stderr.read(4096):
                pass
        except (OSError, ValueError):
            pass

    def _read(self) -> None:
        assert self.process.stdout is not None
        try:
            while not self.stop.is_set():
                frame = self.process.stdout.readline(MAX_FRAME + 1)
                if not frame or len(frame) > MAX_FRAME or not frame.endswith(b"\n"):
                    break
                message = json.loads(frame.decode("utf-8"), object_pairs_hook=_object, parse_constant=_bad_constant)
                received = time.monotonic()
                if not isinstance(message, dict) or type(message.get("version")) is not int:
                    break
                if message["version"] != VERSION:
                    break
                with self.lock:
                    if not self.connected:
                        if message.get("type") != "hello" or not _uuid(message.get("bridgeepoch")):
                            break
                        self.bridgeepoch = message["bridgeepoch"]
                        self.connected = True
                        self.revision += 1
                        self._publish_locked()
                        self._schedule_snapshot_locked()
                    elif message.get("type") == "submit":
                        if not self._receive_locked(message, received):
                            break
                    else:
                        break
        except (OSError, UnicodeError, ValueError, RecursionError):
            pass
        finally:
            self._disconnect()

    @staticmethod
    def _stop_process(process: subprocess.Popen[bytes]) -> None:
        try:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    try:
                        process.wait(timeout=0.5)
                    except subprocess.TimeoutExpired:
                        pass
        except OSError:
            pass

    def _terminate(self) -> None:
        self._stop_process(self.process)

    def _disconnect(self) -> None:
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.connected = False
            self.revision += 1
            self.stop.set()
            self.pending = self.claimed = None
            try:
                self.outgoing.put_nowait(None)
            except queue.Full:
                pass
        threading.Thread(target=self._terminate, name="freehand-qterm-reap", daemon=True).start()

    def close(self) -> None:
        with self.lock:
            if not self.closed:
                self.connected = False
                self.closed = True
                self.stop.set()
                self.pending = self.claimed = None
                try:
                    self.outgoing.put_nowait(None)
                except queue.Full:
                    pass
        self.writer_done.wait(0.25)
        self._terminate()
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass
        for thread in self.threads:
            if thread is not threading.current_thread():
                thread.join(timeout=0.25)

    def _recovery_info(self) -> dict[str, Any]:
        if self.recovery is None or self.recovery_suppressed:
            return {"recovery": False, "lineageid": "", "homeid": ""}
        return self.recovery.info()

    def _recovery_suspended_locked(self) -> bool:
        return self.recovery is not None and self.recovery.suspended()

    def _publish_locked(self) -> None:
        if not self.connected:
            return
        if self._recovery_suspended_locked():
            if self.state != "switching" or self.empty or self.sessionid:
                self.state, self.empty, self.sessionid = "switching", False, ""
                self.semantic = None
                self.revision += 1
        self.sequence += 1
        self._enqueue({"type": "state", "version": VERSION, "launchid": self.launchid, "sequence": self.sequence,
                       "sessiongeneration": self.generation, "sessionid": self.sessionid, "cwd": self.cwd,
                       "home": self.home, "state": self.state, "editorrevision": self.revision,
                       "empty": self.empty, "outcome": self.outcome, "ledger": list(self.ledger),
                       **self._recovery_info()})

    def _heartbeat(self) -> None:
        while not self.stop.wait(0.4):
            with self.lock:
                if not self.connected:
                    continue
                if self.read_active:
                    if self.snapshot_pending and time.monotonic() - self.snapshot_started >= 0.8:
                        if self.state != "unknown" or self.empty:
                            self.state, self.empty = "unknown", False
                            self.semantic = None
                            self.revision += 1
                        self._publish_locked()
                    else:
                        self._schedule_snapshot_locked()
                else:
                    self._publish_locked()

    def _schedule_snapshot_locked(self) -> None:
        if not self.connected or not self.read_active or self.loop is None or self.snapshot_pending:
            return
        self.snapshot_pending = True
        self.snapshot_started = time.monotonic()
        try:
            self.loop.call_soon_threadsafe(self._snapshot_on_loop, self.read_epoch, self.area)
        except RuntimeError:
            self.snapshot_pending = False
            self.state, self.empty = "unknown", False
            self.revision += 1
            self._publish_locked()

    def _snapshot_on_loop(self, epoch: int, area: Any) -> None:
        with self.lock:
            self.snapshot_pending = False
            if not self.connected or not self.read_active or epoch != self.read_epoch or area is not self.area:
                return
            self._observe_locked(area)
            self._publish_locked()

    def changed(self) -> None:
        with self.lock:
            self.revision += 1
            self._schedule_snapshot_locked()

    def switching(self, generation: int) -> None:
        with self.lock:
            self.generation = generation
            self.state, self.empty = "switching", False
            self.semantic = None
            self.revision += 1
            self._publish_locked()

    def recovery_changed(self) -> None:
        with self.lock:
            self.revision += 1
            self._publish_locked()

    def ended(self) -> None:
        with self.lock:
            self.state, self.empty = ("ended" if self.sessionid else "switching"), False
            self.semantic = None
            self.revision += 1
            self._publish_locked()

    def bind(self, host: Any, generation: int) -> None:
        with self.lock:
            self.host = host
            self.generation = generation
            if self._recovery_suspended_locked():
                self.state, self.sessionid = "switching", ""
            else:
                valid = self._identity_locked()
                self.state = "attention" if valid else (
                    "unknown" if self.binding_generation == generation else "switching")
            self.empty = False
            self.semantic = None
            self.revision += 1
            self._publish_locked()

    def _identity_locked(self) -> bool:
        host = self.host
        if host is None:
            self.sessionid = self.cwd = ""
            return False
        found = session.exact(host.dir.name, validate_history=False)
        configured = host.agent.cfg.get("workdir")
        try:
            signature = (str(host.dir), str(session.effective_home()), found, self._disk_signature(host.dir))
            if not (host.busy or host.stopping) and signature != self.history_signature:
                self.history_signature = signature
                self.history_valid = found is not None and session.exact(host.dir.name) == found
                self.history_directory = found[0] if self.history_valid and found is not None else None
            valid = (found is not None and found[0] == host.dir.resolve(strict=True)
                     and isinstance(configured, str) and Path(configured).resolve(strict=True) == found[1]
                     and str(session.effective_home().resolve()) == self.home)
            if host.lease_sessions:
                lease = host.lease
                valid = valid and lease is not None and lease.valid() and lease.directory == found[0]
        except (OSError, RuntimeError, ValueError):
            valid = False
        if valid and found is not None:
            identity = (host.dir.name, str(found[1]))
            valid = (self.binding_generation != self.generation
                     or identity == (self.sessionid, self.cwd))
            if valid:
                self.sessionid, self.cwd = identity
                self.binding_generation = self.generation
        valid = bool(valid and found is not None and self.history_valid and self.history_directory == found[0])
        if not valid:
            self.recovery_suppressed = True
        return valid

    def read_started(self, area: Any) -> None:
        with self.lock:
            self.read_epoch += 1
            self.read_active = True
            self.area = area
            self.loop = area.app.loop
            self.snapshot_pending = False
            self.semantic = None
            self.revision += 1
            if self.connected:
                self._observe_locked(area)
                self._publish_locked()

    def read_finished(self, area: Any) -> None:
        with self.lock:
            if area is not self.area or not self.read_active:
                return
            self.read_active = False
            self.loop = None
            self.snapshot_pending = False
            self.state, self.empty = "attention", False
            self.semantic = None
            self.revision += 1
            if self.pending is not None:
                self._finish_locked(self.pending, "refused", "not-ready")
            if self.claimed is not None:
                self.claimed.exit_revision = self.revision
            self._publish_locked()

    @staticmethod
    def _input_pending(area: Any) -> bool:
        app = area.app
        processor = app.key_processor
        input_ = app.input
        parser = getattr(input_, "vt100_parser", None)
        if (getattr(processor, "input_queue", None) or getattr(processor, "key_buffer", None)
                or getattr(input_, "_buffer", None) or getattr(parser, "pending", None)
                or getattr(parser, "_in_bracketed_paste", False)):
            return True
        if parser is not None:
            frame = getattr(getattr(parser, "_input_parser", None), "gi_frame", None)
            if frame is None or frame.f_locals.get("prefix"):
                return True
        try:
            return bool(select.select([input_.fileno()], [], [], 0)[0])
        except (AttributeError, OSError, TypeError, ValueError):
            return True

    @staticmethod
    def _disk_signature(directory: Path) -> tuple[Any, ...]:
        signature = []
        for path in (directory / "session.json", directory / "config.json", directory / "prompt.md",
                     directory / ".state", directory / ".state" / "meta.json", directory / "transcript.json"):
            try:
                stat = path.lstat()
                signature.append((stat.st_ino, stat.st_mtime_ns, stat.st_size, stat.st_mode))
            except OSError:
                signature.append(None)
        return tuple(signature)

    def _assessment_locked(self, area: Any, *, active: bool) -> tuple[str, bool, tuple[Any, ...]]:
        host = self.host
        if self._recovery_suspended_locked():
            return "switching", False, ("switching", self.generation)
        if host is None or not self._identity_locked():
            state = "unknown" if self.binding_generation == self.generation else "switching"
            return state, False, (state, self.generation)
        app = area.app
        editor = (active and self.read_active and area.editor_rendered and app.is_running and not app.is_done
                  and app.layout.has_focus(area.buffer) and not getattr(app, "_running_in_terminal", False))
        with host.queue_lock:
            busy = bool(host.busy or host.stopping or host.queued)
        attention = (not editor or host.asking is not None or host.setup_due or bool(host.first)
                     or bool(host.prefill) or area.finding is not None or area.help or area.menu_visible()
                     or area.external_editing or self._input_pending(area))
        try:
            credentials = session.credentials_problem(host.agent.cfg) is None
        except Exception:  # noqa: BLE001
            credentials = False
        available = session_available(host.dir) if not busy else False
        empty = not area.buffer.text
        state = ("busy" if busy or not available else "attention" if attention or not credentials else "idle")
        semantic = (state, empty, self.sessionid, self.cwd, self.generation, credentials,
                    self._disk_signature(host.dir))
        return state, empty and state == "idle", semantic

    def _observe_locked(self, area: Any) -> None:
        state, empty, semantic = self._assessment_locked(area, active=True)
        if semantic != self.semantic:
            self.semantic = semantic
            self.revision += 1
        self.state, self.empty = state, empty

    def _receive_locked(self, message: dict[str, Any], received: float) -> bool:
        requestid = message.get("requestid")
        required = ("launchid", "bridgeepoch", "sessionid", "sessiongeneration", "editorrevision", "ttlms", "text")
        if not _uuid(requestid) or any(key not in message for key in required):
            return False
        previous = self.outcomes.get(requestid, ...)
        if previous is not ...:
            if message["launchid"] != self.launchid or message["bridgeepoch"] != self.bridgeepoch:
                return False
            if previous is not None:
                self._ack_locked(requestid, *previous)
            return True
        if len(self.outcomes) >= MAX_REQUESTS:
            self._ack_locked(requestid, "refused", "capacity")
            return True
        self.outcomes[requestid] = None
        ttl = message["ttlms"]
        generation, revision = message["sessiongeneration"], message["editorrevision"]
        if (type(ttl) is not int or ttl <= 0 or type(generation) is not int
                or type(revision) is not int or not isinstance(message["sessionid"], str)):
            self._finish_id_locked(requestid, "refused", "invalid")
            return True
        reason = _plain(message["text"])
        if reason:
            self._finish_id_locked(requestid, "refused", reason)
            return True
        if message["launchid"] != self.launchid or message["bridgeepoch"] != self.bridgeepoch:
            self._finish_id_locked(requestid, "refused", "stale")
            return True
        if not self.read_active or self.loop is None or self.pending is not None or self.claimed is not None:
            self._finish_id_locked(requestid, "refused", "not-ready")
            return True
        request = _Request(requestid, message["sessionid"], generation, revision, message["text"],
                           received + min(ttl, 2**31 - 1) / 1000, self.read_epoch)
        self.pending = request
        try:
            self.loop.call_soon_threadsafe(self._claim_on_loop, request)
        except RuntimeError:
            self._finish_locked(request, "refused", "not-ready")
        return True

    def _claim_on_loop(self, request: _Request) -> None:
        with self.lock:
            if request is not self.pending:
                return
            if not self.connected or not self.read_active or request.read_epoch != self.read_epoch:
                self._finish_locked(request, "refused", "disconnected" if not self.connected else "not-ready")
                return
            if time.monotonic() >= request.deadline:
                self._finish_locked(request, "refused", "expired")
                return
            self._observe_locked(self.area)
            if (request.generation != self.generation or request.sessionid != self.sessionid
                    or request.revision != self.revision):
                self._finish_locked(request, "refused", "stale")
                return
            if self.state != "idle" or not self.empty:
                self._finish_locked(request, "refused", "not-ready")
                return
            request.cwd = self.cwd
            request.disk_signature = self._disk_signature(self.host.dir)
            self.pending, self.claimed = None, request
            try:
                self.area.app.exit(result=SUBMIT)
            except RuntimeError:
                self._finish_locked(request, "refused", "not-ready")

    def dispatch(self, host: Any) -> None:
        with self.lock:
            request = self.claimed
            if request is None:
                return
            if self._recovery_suspended_locked():
                self._finish_locked(request, "refused", "not-ready")
                return
            if not self.connected:
                self._finish_locked(request, "refused", "disconnected")
                return
            if time.monotonic() >= request.deadline:
                self._finish_locked(request, "refused", "expired")
                return
            if (host is not self.host or request.read_epoch != self.read_epoch
                    or request.exit_revision != self.revision or request.generation != self.generation
                    or not self._identity_locked() or request.sessionid != self.sessionid or request.cwd != self.cwd
                    or request.disk_signature != self._disk_signature(host.dir)):
                self._finish_locked(request, "refused", "stale")
                return
            with host.queue_lock:
                busy = bool(host.busy or host.stopping or host.queued)
            try:
                credentials = session.credentials_problem(host.agent.cfg) is None
            except Exception:  # noqa: BLE001
                credentials = False
            if (busy or host.asking is not None or host.setup_due or host.first or host.prefill
                    or self.area.buffer.text or self.area.finding or self.area.help or self.area.external_editing
                    or self._input_pending(self.area) or not credentials or not session_available(host.dir)):
                self._finish_locked(request, "refused", "not-ready")
                return
            try:
                host.renderer.user(request.text)
            except Exception:  # noqa: BLE001
                self._finish_locked(request, "refused", "not-ready")
                return
            try:
                host.start_turn(request.text, [])
            except Exception:  # noqa: BLE001
                self._disconnect()
                return
            self._finish_locked(request, "accepted", "")

    def _ack_locked(self, requestid: str, status: str, reason: str) -> None:
        if self.connected:
            self._enqueue({"type": "ack", "version": VERSION, "launchid": self.launchid,
                           "requestid": requestid, "status": status, "reason": reason})

    def _finish_id_locked(self, requestid: str, status: str, reason: str) -> None:
        self.outcomes[requestid] = (status, reason)
        self.ledger.append({"requestid": requestid, "status": status, "reason": reason})
        self.outcome = status
        self._ack_locked(requestid, status, reason)
        self._publish_locked()

    def _finish_locked(self, request: _Request, status: str, reason: str) -> None:
        if self.pending is request:
            self.pending = None
        if self.claimed is request:
            self.claimed = None
        request.text = ""
        self._finish_id_locked(request.requestid, status, reason)
