"""Private, veto-only recovery state for Qterm-managed terminal sessions."""
from __future__ import annotations

import base64
import contextlib
import ctypes
import errno
import json
import os
import re
import secrets
import stat
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

from freehand import session

VERSION = 1
MAX_RECORD = 64 * 1024
RECOVERY_DIR = ".qterm-recovery"
HOME_FILE = "home.json"
CREATE_LOCK = "creation.lock"
CREATE_TIMEOUT = 2.0
UNRESTORABLE_REASON = "session-identity-unavailable"
TUPLE_KEYS = frozenset(("version", "lineageid", "homeid", "sessiongeneration", "sessionid", "cwd", "home"))
PUBLIC_RECORD_KEYS = TUPLE_KEYS | {"state"}
RECORD_KEYS = PUBLIC_RECORD_KEYS | {"locktoken"}


class RecoveryError(OSError):
    pass


class RecoveryIdentityError(RecoveryError):
    pass


def _uuid(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        return str(uuid.UUID(value)) == value
    except ValueError:
        return False


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RecoveryError("duplicate recovery field")
        result[key] = value
    return result


def _constant(value: str) -> None:
    raise RecoveryError("invalid recovery number")


def _json(raw: bytes) -> dict[str, Any]:
    if len(raw) > MAX_RECORD:
        raise RecoveryError("recovery data is too large")
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs, parse_constant=_constant)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise RecoveryError("invalid recovery data") from exc
    if not isinstance(value, dict):
        raise RecoveryError("invalid recovery data")
    return value


def _path(value: Any) -> bool:
    if not isinstance(value, str) or not value or "\x00" in value or not os.path.isabs(value):
        return False
    try:
        value.encode("utf-8")
        return os.path.normpath(value) == value
    except (OSError, UnicodeError, ValueError):
        return False


def _tuple(value: Any, keys: frozenset[str] = TUPLE_KEYS) -> dict[str, Any]:
    expected = keys | {"reason"} if keys == RECORD_KEYS and isinstance(value, dict) and (
        value.get("state") == "unrestorable") else keys
    if not isinstance(value, dict) or set(value) != expected:
        raise RecoveryIdentityError("invalid recovery fields")
    if (type(value["version"]) is not int or value["version"] != VERSION
            or not _uuid(value["lineageid"]) or not _uuid(value["homeid"])
            or type(value["sessiongeneration"]) is not int or not 0 < value["sessiongeneration"] < 2**63
            or not isinstance(value["sessionid"], str) or not session.SESSION_ID.fullmatch(value["sessionid"])
            or not _path(value["cwd"]) or not _path(value["home"])):
        raise RecoveryIdentityError("invalid recovery identity")
    if keys == RECORD_KEYS:
        if (value["state"] not in ("stable", "switching", "unrestorable", "ended")
                or not isinstance(value["locktoken"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", value["locktoken"])
                or (value["state"] == "unrestorable" and value["reason"] != UNRESTORABLE_REASON)):
            raise RecoveryIdentityError("invalid recovery state")
    return value


def decode_expect(value: str) -> dict[str, Any]:
    if (not isinstance(value, str) or len(value) > (MAX_RECORD * 4 // 3 + 4)
            or not re.fullmatch(r"[A-Za-z0-9_-]+", value)):
        raise RecoveryError("invalid recovery expectation")
    try:
        encoded = value.encode("ascii")
        raw = base64.b64decode(encoded + b"=" * (-len(encoded) % 4), altchars=b"-_", validate=True)
    except (ValueError, UnicodeError) as exc:
        raise RecoveryError("invalid recovery expectation") from exc
    if base64.urlsafe_b64encode(raw).rstrip(b"=") != encoded:
        raise RecoveryError("invalid recovery expectation")
    return _tuple(_json(raw))


def _private(fd: int, directory: bool = False) -> os.stat_result:
    info = os.fstat(fd)
    mode = stat.S_IMODE(info.st_mode)
    kind_ok = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)
    unsafe_mode = 0o7077 if directory else 0o7177
    if (not kind_ok or info.st_uid != os.geteuid() or mode & unsafe_mode
            or (not directory and info.st_nlink != 1)):
        raise RecoveryError("unsafe recovery storage")
    return info


def _flags(directory: bool = False, write: bool = False) -> int:
    if fcntl is None or not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
        raise RecoveryError("recovery locking is unavailable")
    flags = (os.O_RDWR if write else os.O_RDONLY) | os.O_NOFOLLOW | getattr(os, "O_CLOEXEC", 0) | os.O_NONBLOCK
    return flags | (os.O_DIRECTORY if directory else 0)


def _home_path() -> str:
    path = os.path.abspath(os.fspath(session.effective_home()))
    if not _path(path):
        raise RecoveryError("unsafe recovery home")
    return path


def _open_home(path: str, create: bool) -> int:
    fd = os.open("/", _flags(directory=True))
    try:
        for component in Path(path).parts[1:]:
            try:
                child = os.open(component, _flags(directory=True), dir_fd=fd)
            except FileNotFoundError:
                if not create:
                    raise
                try:
                    os.mkdir(component, 0o700, dir_fd=fd)
                    os.fsync(fd)
                except FileExistsError:
                    pass
                child = os.open(component, _flags(directory=True), dir_fd=fd)
            os.close(fd)
            fd = child
        _private(fd, directory=True)
        return fd
    except BaseException:
        os.close(fd)
        raise


def _same_file(fd: int, directory: int, name: str) -> bool:
    try:
        opened = _private(fd)
        current = os.stat(name, dir_fd=directory, follow_symlinks=False)
        return (stat.S_ISREG(current.st_mode) and current.st_uid == os.geteuid()
                and not (stat.S_IMODE(current.st_mode) & 0o7077) and current.st_nlink == 1
                and (opened.st_dev, opened.st_ino) == (current.st_dev, current.st_ino))
    except OSError:
        return False


def _read_fd(fd: int, directory: int, name: str) -> dict[str, Any]:
    before = _private(fd)
    if before.st_size > MAX_RECORD:
        raise RecoveryError("recovery data is too large")
    os.lseek(fd, 0, os.SEEK_SET)
    chunks, size = [], 0
    while size <= MAX_RECORD:
        chunk = os.read(fd, min(8192, MAX_RECORD + 1 - size))
        if not chunk:
            break
        chunks.append(chunk)
        size += len(chunk)
    after = _private(fd)
    if ((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
            != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
            or not _same_file(fd, directory, name)):
        raise RecoveryError("recovery data changed while reading")
    return _json(b"".join(chunks))


def _read(directory: int, name: str) -> dict[str, Any]:
    fd = os.open(name, _flags(), dir_fd=directory)
    try:
        return _read_fd(fd, directory, name)
    finally:
        os.close(fd)


def _write_all(fd: int, data: bytes) -> None:
    while data:
        count = os.write(fd, data)
        if count <= 0:
            raise RecoveryError("cannot write recovery data")
        data = data[count:]


def _data(value: dict[str, Any]) -> bytes:
    raw = (json.dumps(value, ensure_ascii=True, separators=(",", ":")) + "\n").encode("ascii")
    if len(raw) > MAX_RECORD:
        raise RecoveryError("recovery data is too large")
    return raw


def _publish_new(directory: int, temporary: str, name: str) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform.startswith("linux"):
        rename, flag = getattr(libc, "renameat2", None), 1
    elif sys.platform == "darwin":
        rename, flag = getattr(libc, "renameatx_np", None), 4
    else:
        rename, flag = None, 0
    if rename is None:
        raise RecoveryError("atomic recovery creation is unavailable")
    rename.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    if rename(directory, os.fsencode(temporary), directory, os.fsencode(name), flag) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), name)


def _create_file(directory: int, name: str, value: dict[str, Any]) -> None:
    temporary = f".create-{uuid.uuid4()}.tmp"
    fd = os.open(temporary, _flags(write=True) | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
    try:
        try:
            _private(fd)
            _write_all(fd, _data(value))
            os.fsync(fd)
        finally:
            os.close(fd)
        _publish_new(directory, temporary, name)
        os.fsync(directory)
    finally:
        try:
            os.unlink(temporary, dir_fd=directory)
        except FileNotFoundError:
            pass


@contextlib.contextmanager
def _creation_lock(directory: "_Directory"):
    try:
        fd = os.open(CREATE_LOCK, _flags(write=True) | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory.fd)
        created = True
    except FileExistsError:
        fd = os.open(CREATE_LOCK, _flags(write=True), dir_fd=directory.fd)
        created = False
    try:
        _private(fd)
        if not _same_file(fd, directory.fd, CREATE_LOCK):
            raise RecoveryError("unsafe recovery creation lock")
        deadline = time.monotonic() + CREATE_TIMEOUT
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN):
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RecoveryError("recovery creation lock timed out") from exc
                time.sleep(min(0.01, remaining))
        if not directory.visible() or not _same_file(fd, directory.fd, CREATE_LOCK):
            raise RecoveryError("recovery creation lock changed")
        if created:
            os.fsync(fd)
            os.fsync(directory.fd)
        yield
    finally:
        os.close(fd)


class _Directory:
    def __init__(self, create: bool) -> None:
        self.home = _home_path()
        self.homefd = _open_home(self.home, create)
        self.fd = -1
        try:
            if create:
                try:
                    os.mkdir(RECOVERY_DIR, 0o700, dir_fd=self.homefd)
                    os.fsync(self.homefd)
                except FileExistsError:
                    pass
            self.fd = os.open(RECOVERY_DIR, _flags(directory=True), dir_fd=self.homefd)
            _private(self.fd, directory=True)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1
        if self.homefd >= 0:
            os.close(self.homefd)
            self.homefd = -1

    def visible(self) -> bool:
        try:
            home = _open_home(self.home, False)
            try:
                a, b = os.fstat(home), _private(self.homefd, directory=True)
                if (a.st_dev, a.st_ino) != (b.st_dev, b.st_ino):
                    return False
            finally:
                os.close(home)
            current = os.stat(RECOVERY_DIR, dir_fd=self.homefd, follow_symlinks=False)
            opened = _private(self.fd, directory=True)
            return (stat.S_ISDIR(current.st_mode) and current.st_uid == os.geteuid()
                    and not (stat.S_IMODE(current.st_mode) & 0o7077)
                    and (current.st_dev, current.st_ino) == (opened.st_dev, opened.st_ino))
        except OSError:
            return False

    def homeid(self, create: bool) -> str:
        try:
            data = _read(self.fd, HOME_FILE)
        except FileNotFoundError:
            if not create:
                raise
            with _creation_lock(self):
                try:
                    data = _read(self.fd, HOME_FILE)
                except FileNotFoundError:
                    try:
                        _create_file(self.fd, HOME_FILE, {"version": VERSION, "homeid": str(uuid.uuid4())})
                    except FileExistsError:
                        pass
                    data = _read(self.fd, HOME_FILE)
        if (set(data) != {"version", "homeid"} or type(data["version"]) is not int
                or data["version"] != VERSION or not _uuid(data["homeid"])):
            raise RecoveryError("invalid recovery home identity")
        return data["homeid"]


def _lock_token(directory: _Directory, lineageid: str, fd: int) -> str:
    data = _read_fd(fd, directory.fd, f"{lineageid}.lock")
    if (set(data) != {"version", "token"} or type(data["version"]) is not int or data["version"] != VERSION
            or not isinstance(data["token"], str) or not re.fullmatch(r"[0-9a-f]{64}", data["token"])):
        raise RecoveryError("invalid recovery lease token")
    return data["token"]


def _record(directory: _Directory, lineageid: str, homeid: str, token: str) -> dict[str, Any]:
    data = _tuple(_read(directory.fd, f"{lineageid}.json"), RECORD_KEYS)
    if data["lineageid"] != lineageid or data["homeid"] != homeid or data["home"] != directory.home:
        raise RecoveryError("recovery identity mismatch")
    if data["locktoken"] != token:
        raise RecoveryError("recovery lease identity changed")
    return data


def _lock(directory: _Directory, lineageid: str, create: bool) -> tuple[int, str]:
    name = f"{lineageid}.lock"

    def acquire() -> tuple[int, str]:
        fd = os.open(name, _flags(), dir_fd=directory.fd)
        try:
            token = _lock_token(directory, lineageid, fd)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not directory.visible() or _lock_token(directory, lineageid, fd) != token:
                raise RecoveryError("unsafe recovery lease")
            return fd, token
        except BaseException:
            os.close(fd)
            raise

    if not create:
        return acquire()
    with _creation_lock(directory):
        _create_file(directory.fd, name, {"version": VERSION, "token": secrets.token_hex(32)})
        return acquire()


def query(lineageid: str) -> dict[str, Any]:
    if not _uuid(lineageid):
        raise RecoveryError("invalid recovery lineage")
    directory = _Directory(False)
    fd = -1
    try:
        homeid = directory.homeid(False)
        name = f"{lineageid}.lock"
        fd = os.open(name, _flags(), dir_fd=directory.fd)
        if not _same_file(fd, directory.fd, name) or not directory.visible():
            raise RecoveryError("unsafe recovery lease")
        token = _lock_token(directory, lineageid, fd)
        record = _record(directory, lineageid, homeid, token)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN):
                raise
            live = True
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)
            live = False
        if not directory.visible() or _lock_token(directory, lineageid, fd) != token:
            raise RecoveryError("recovery lease changed")
        public = {key: record[key] for key in PUBLIC_RECORD_KEYS}
        if record["state"] == "unrestorable":
            public["reason"] = record["reason"]
        return {**public, "live": live}
    finally:
        if fd >= 0:
            os.close(fd)
        directory.close()


class Recovery:
    def __init__(self, directory: _Directory, fd: int, lineageid: str, homeid: str, locktoken: str,
                 record: dict[str, Any] | None = None) -> None:
        self.directory, self.fd = directory, fd
        self.lineageid, self.homeid, self.locktoken, self.record = lineageid, homeid, locktoken, record
        self.generation = record["sessiongeneration"] if record else 0
        self.restored = record is not None
        self.enforced = self.restored
        self.available = True
        self.finished = False
        self.switch_from: tuple[int, str, str, str] | None = None
        self.lock = threading.RLock()

    @classmethod
    def new(cls) -> "Recovery":
        directory = _Directory(True)
        fd = -1
        try:
            homeid = directory.homeid(True)
            lineageid = str(uuid.uuid4())
            fd, locktoken = _lock(directory, lineageid, True)
            return cls(directory, fd, lineageid, homeid, locktoken)
        except BaseException:
            if fd >= 0:
                os.close(fd)
            directory.close()
            raise

    @classmethod
    def restore(cls, expected: dict[str, Any]) -> "Recovery":
        expected = _tuple(expected)
        directory = _Directory(False)
        fd = -1
        try:
            homeid = directory.homeid(False)
            if expected["home"] != directory.home or expected["homeid"] != homeid:
                raise RecoveryError("recovery home mismatch")
            fd, locktoken = _lock(directory, expected["lineageid"], False)
            record = _record(directory, expected["lineageid"], homeid, locktoken)
            if record["state"] != "stable" or any(record[key] != expected[key] for key in TUPLE_KEYS):
                raise RecoveryError("recovery expectation no longer matches")
            result = cls(directory, fd, expected["lineageid"], homeid, locktoken, record)
            if not result._valid():
                raise RecoveryError("recovery lease changed")
            return result
        except BaseException:
            if fd >= 0:
                os.close(fd)
            directory.close()
            raise

    def _valid(self) -> bool:
        try:
            return (self.fd >= 0 and self.directory.visible()
                    and _lock_token(self.directory, self.lineageid, self.fd) == self.locktoken
                    and self.directory.homeid(False) == self.homeid
                    and (self.record is None or _record(self.directory, self.lineageid, self.homeid, self.locktoken)
                         == self.record))
        except OSError:
            return False

    def info(self) -> dict[str, Any]:
        with self.lock:
            if self.available and not self._valid():
                self.available = False
            return {"recovery": self.available, "lineageid": self.lineageid if self.available else "",
                    "homeid": self.homeid if self.available else ""}

    def suspended(self) -> bool:
        with self.lock:
            return bool(self.enforced and self.record and self.record["state"] in ("switching", "unrestorable"))

    def _current(self) -> None:
        if not self._valid() or self.directory.homeid(False) != self.homeid:
            raise RecoveryError("recovery lease is no longer valid")
        name = f"{self.lineageid}.json"
        if self.record is None:
            try:
                os.stat(name, dir_fd=self.directory.fd, follow_symlinks=False)
            except FileNotFoundError:
                return
            raise RecoveryError("unexpected recovery record")
        if _record(self.directory, self.lineageid, self.homeid, self.locktoken) != self.record:
            raise RecoveryError("recovery record changed")

    def _write(self, state: str, generation: int, sessionid: str, cwd: str) -> None:
        value = {"version": VERSION, "lineageid": self.lineageid, "homeid": self.homeid,
                 "sessiongeneration": generation, "sessionid": sessionid, "cwd": cwd, "home": self.directory.home,
                 "state": state, "locktoken": self.locktoken}
        if state == "unrestorable":
            value["reason"] = UNRESTORABLE_REASON
        record = _tuple(value, RECORD_KEYS)
        if self.finished or (self.record is not None and self.record["state"] == "ended" and state != "ended"):
            raise RecoveryIdentityError("recovery lineage has ended")
        self._current()
        name, temporary = f"{self.lineageid}.json", f".{self.lineageid}-{uuid.uuid4()}.tmp"
        fd = os.open(temporary, _flags(write=True) | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=self.directory.fd)
        try:
            try:
                _private(fd)
                _write_all(fd, _data(record))
                os.fsync(fd)
            finally:
                os.close(fd)
            self._current()
            os.replace(temporary, name, src_dir_fd=self.directory.fd, dst_dir_fd=self.directory.fd)
            self.record, self.generation = record, generation
            os.fsync(self.directory.fd)
        finally:
            try:
                os.unlink(temporary, dir_fd=self.directory.fd)
            except FileNotFoundError:
                pass

    def initial(self, generation: int, sessionid: str, cwd: str) -> bool:
        with self.lock:
            try:
                if self.restored:
                    self._current()
                    if (self.record is None or self.record["state"] != "stable"
                            or (generation, sessionid, cwd) != (
                                self.record["sessiongeneration"], self.record["sessionid"], self.record["cwd"])):
                        raise RecoveryError("restored session changed")
                else:
                    self._write("stable", generation, sessionid, cwd)
                    self.enforced = True
                return True
            except OSError:
                self.available = False
                if self.restored:
                    raise
                return False

    def check_restored(self) -> None:
        with self.lock:
            if self.restored:
                self._current()

    def switching(self, generation: int, sessionid: str | None = None, cwd: str | None = None) -> None:
        with self.lock:
            if not self.enforced:
                return
            if self.finished or self.record is None:
                raise RecoveryIdentityError("recovery lineage is unavailable")
            reconciling = (self.switch_from is not None and self.switch_from[0] == self.generation
                           and generation == self.generation + 1)
            try:
                if reconciling:
                    self._abort_pending()
                    reconciling = False
                if self.record["state"] in ("stable", "unrestorable"):
                    if generation != self.generation + 1:
                        raise RecoveryIdentityError("recovery switch generation changed")
                    source = (self.record["sessionid"], self.record["cwd"])
                    if sessionid is not None and (sessionid, cwd) != source:
                        raise RecoveryIdentityError("recovery switch identity changed")
                    self.switch_from = (generation, self.record["state"], *source)
                elif (self.record["state"] != "switching" or self.switch_from is None
                      or generation != self.generation or self.switch_from[0] != generation):
                    raise RecoveryIdentityError("recovery switch identity changed")
                _, _, source_id, source_cwd = self.switch_from
                if sessionid is not None and (sessionid, cwd) != (source_id, source_cwd):
                    raise RecoveryIdentityError("recovery switch identity changed")
                self._write("switching", generation, source_id, source_cwd)
            except RecoveryIdentityError:
                raise
            except OSError as exc:
                if reconciling:
                    self._restore_switching()
                raise RecoveryError("Qterm recovery write failed; session switch refused") from exc

    def stable(self, generation: int, sessionid: str, cwd: str) -> None:
        with self.lock:
            if not self.enforced:
                return
            if (self.finished or self.switch_from is None or self.switch_from[0] != generation or self.record is None
                    or self.record["state"] != "switching" or self.generation != generation):
                raise RecoveryIdentityError("recovery switch identity changed")
            state = "stable"
            if not sessionid and not cwd:
                state = "unrestorable"
                sessionid, cwd = self.switch_from[2:]
            try:
                self._write(state, generation, sessionid, cwd)
            except RecoveryIdentityError:
                raise
            except OSError as exc:
                self._restore_switching()
                raise RecoveryError("Qterm recovery write failed; session switch refused") from exc

    def committed(self, generation: int) -> None:
        with self.lock:
            if not self.enforced:
                return
            if (self.finished or self.record is None or self.record["state"] not in ("stable", "unrestorable")
                    or self.generation != generation
                    or (self.switch_from is not None and self.switch_from[0] != generation)):
                raise RecoveryIdentityError("recovery switch identity changed")
            self.switch_from = None

    def _abort_pending(self) -> None:
        if self.switch_from is None or self.record is None:
            raise RecoveryIdentityError("recovery switch identity changed")
        generation, state, sessionid, cwd = self.switch_from
        if (self.record["state"], self.record["sessiongeneration"], self.record["sessionid"], self.record["cwd"]) == (
                state, generation, sessionid, cwd):
            self._current()
            os.fsync(self.directory.fd)
        else:
            self._write(state, generation, sessionid, cwd)
        self.switch_from = None

    def _restore_switching(self) -> None:
        if self.switch_from is None or self.record is None or self.record["state"] == "switching":
            return
        generation, _, sessionid, cwd = self.switch_from
        with contextlib.suppress(OSError):
            self._write("switching", generation, sessionid, cwd)

    def abort(self, generation: int, sessionid: str | None = None, cwd: str | None = None) -> None:
        with self.lock:
            if not self.enforced:
                return
            if (self.switch_from is None or self.switch_from[0] != generation
                    or (sessionid is not None and (sessionid, cwd) != self.switch_from[2:])):
                raise RecoveryIdentityError("recovery switch identity changed")
            try:
                self._abort_pending()
            except RecoveryIdentityError:
                raise
            except OSError as exc:
                self._restore_switching()
                raise RecoveryError("Qterm recovery could not settle the previous session") from exc

    def ended(self, generation: int, sessionid: str | None = None, cwd: str | None = None) -> None:
        with self.lock:
            if self.finished:
                return
            if not self.enforced:
                self.finished = True
                return
            if self.record is None:
                raise RecoveryIdentityError("recovery identity is unavailable")
            source = (self.record["sessionid"], self.record["cwd"])
            if sessionid is not None and (sessionid, cwd) != source:
                raise RecoveryIdentityError("recovery exit identity changed")
            try:
                if self.record["state"] == "ended":
                    self._current()
                    os.fsync(self.directory.fd)
                else:
                    self._write("ended", max(generation, self.generation), *source)
                self.finished = True
            except RecoveryIdentityError:
                raise
            except OSError as exc:
                raise RecoveryError("Qterm recovery write failed; exit could not be recorded") from exc

    def close(self) -> None:
        with self.lock:
            if self.fd >= 0:
                os.close(self.fd)
                self.fd = -1
            self.directory.close()
