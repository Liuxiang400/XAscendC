"""Exception-safe run ownership and a small emergency metadata reserve."""
from __future__ import annotations
from contextlib import contextmanager
import json
import os
import socket

from cannbench_adapter.fsutil import atomic_write_text, owner_alive, utc_now


@contextmanager
def _owned_run_lifecycle(store):
    if store is None:
        yield
        return
    claim = store.run_dir / ".running.json"
    reserve = store.run_dir / ".metadata-reserve"
    if claim.exists():
        previous = json.loads(claim.read_text())
        if owner_alive(previous) is not False:
            raise RuntimeError("run directory already has an active or remote owner")
        claim.unlink()
    owner = {"pid": os.getpid(), "host": socket.gethostname(), "started_at": utc_now()}
    fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(owner, stream)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        with reserve.open("wb") as stream:
            stream.write(b"0" * 65536)
            stream.flush()
            os.fsync(stream.fileno())
        meta = store.load_run_meta()
        if meta and meta.get("status") not in {"completed", "aborted"}:
            meta.update(status="running", owner=owner)
            atomic_write_text(store.meta_path, json.dumps(meta) + "\n", durable=True)
        yield
    except BaseException as exc:
        reserve.unlink(missing_ok=True)
        # Do not fabricate a finished event or advance the resume cursor. The
        # existing journal remains authoritative if checkpoint writing failed.
        meta = store.load_run_meta() or {"run_id": store.run_id}
        meta.update(status="interrupted", owner=owner, interrupted_at=utc_now(),
                    error=f"{type(exc).__name__}: {exc}", resumable=True)
        atomic_write_text(store.meta_path, json.dumps(meta) + "\n", durable=True)
        raise
    finally:
        reserve.unlink(missing_ok=True)
        claim.unlink(missing_ok=True)


@contextmanager
def exclusive_run_lock(run_dir):
    """Serialize controller ownership and maintenance of the same run."""
    with (run_dir / ".owner.lock").open("a+b") as stream:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            if not stream.read(1):
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("run directory already has an active owner") from exc
        else:
            import fcntl
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError("run directory already has an active owner") from exc
        try:
            yield
        finally:
            if os.name == "nt":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@contextmanager
def run_lifecycle(store):
    """Keep stale-owner inspection and replacement under a persistent OS lock."""
    if store is None:
        yield
        return
    with exclusive_run_lock(store.run_dir):
        with _owned_run_lifecycle(store):
            yield


__all__ = ["owner_alive", "run_lifecycle", "exclusive_run_lock"]
