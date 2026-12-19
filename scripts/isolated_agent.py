#!/usr/bin/env python3
"""Linux Landlock launcher. No fallback: unsupported isolation aborts the run.

The controller supplies explicit read/write roots. Restrictions are inherited
by every child, including an agent's elevated shell. Platform-neutral code
selects this executable through experiment.isolation_launcher.
"""
from __future__ import annotations
import argparse
import ctypes
import json
import os
from pathlib import Path
import sys


def restrict(read_roots, write_roots):
    if sys.platform != "linux":
        raise RuntimeError("this isolation wrapper requires Linux Landlock")
    libc = ctypes.CDLL(None, use_errno=True)
    abi = libc.syscall(444, 0, 0, 1)
    if abi < 1:
        raise OSError(ctypes.get_errno(), "Landlock is unavailable; isolated run aborted")
    # v1 handles execution, read/write, directory listing, creation and removal.
    handled = (1 << 13) - 1
    if abi >= 2:
        handled |= 1 << 13  # REFER: prevent cross-root rename/link escapes
    if abi >= 3:
        handled |= 1 << 14  # TRUNCATE
    class Ruleset(ctypes.Structure):
        _fields_ = [("handled_access_fs", ctypes.c_uint64)]
    class Beneath(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]
    attr = Ruleset(handled)
    ruleset = libc.syscall(444, ctypes.byref(attr), ctypes.sizeof(attr), 0)
    if ruleset < 0:
        raise OSError(ctypes.get_errno(), "cannot create Landlock ruleset")
    try:
        for paths, access in ((read_roots, 1 | 4 | 8), (write_roots, handled)):
            for raw in paths:
                path = Path(raw).resolve(strict=True)
                flags = access if path.is_dir() else access & (1 | 2 | 4 | (1 << 14))
                fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
                try:
                    rule = Beneath(flags, fd)
                    if libc.syscall(445, ruleset, 1, ctypes.byref(rule), 0) != 0:
                        raise OSError(ctypes.get_errno(), f"cannot isolate {path}")
                finally:
                    os.close(fd)
        if libc.prctl(38, 1, 0, 0, 0) != 0 or libc.syscall(446, ruleset, 0) != 0:
            raise OSError(ctypes.get_errno(), "cannot enforce Landlock ruleset")
    finally:
        os.close(ruleset)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    policy = json.loads(args.policy.read_text())
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    restrict(policy["read_roots"], policy["write_roots"])
    os.execvpe(command[0], command, os.environ)


if __name__ == "__main__":
    main()
