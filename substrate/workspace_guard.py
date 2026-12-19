#!/usr/bin/env python3
"""Best-effort Claude Code PreToolUse workspace boundary.

This is a policy guard, not an OS sandbox. It blocks direct path escapes through
built-in file tools and common Bash escape forms while retaining local builds.
"""
from __future__ import annotations
import argparse, json, os, re, shlex, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FILE_FIELDS={"Read":["file_path"],"Write":["file_path"],"Edit":["file_path"],"Glob":["path"],"Grep":["path"]}
WRITE_TOOLS={"Write","Edit"}
SHELL_META_PATH=re.compile(r"(^|[\s;|&()<>{}])(?:\.\.?/|~(?:/|\s|$)|\$\{?(?:HOME|PWD|OLDPWD)\}?)")
SENSITIVE_ABS=re.compile(r"(?<![A-Za-z0-9_])/(?:root|home|proc|sys|dev|etc|var|opt|tmp)(?:/|\b)")
INLINE_CODE=re.compile(r"(?:^|[;&|]\s*)(?:python(?:3(?:\.\d+)?)?|node|perl|ruby|bash|sh|zsh)\s+(?:-[A-Za-z]*[ce]|-c)\b")
DISCOVERY=re.compile(r"(?:^|[;&|]\s*)(?:find|locate)\s+(?:/|~|\.\.)")
SUCCESSFUL_OPS="successful_ops"

def inside(path_value: str, workspace: Path) -> bool:
    if not path_value: return True
    path=Path(os.path.expandvars(os.path.expanduser(path_value)))
    resolved=(path if path.is_absolute() else workspace/path).resolve(strict=False)
    return resolved==workspace or workspace in resolved.parents

def under_successful_ops(path_value: str, workspace: Path) -> bool:
    if not path_value: return False
    path=Path(os.path.expandvars(os.path.expanduser(path_value)))
    resolved=(path if path.is_absolute() else workspace/path).resolve(strict=False)
    bank=(workspace/SUCCESSFUL_OPS).resolve(strict=False)
    return resolved==bank or bank in resolved.parents

def decision(reason: str|None):
    if reason:
        return {"hookSpecificOutput":{"hookEventName":"PreToolUse","permissionDecision":"deny","permissionDecisionReason":reason}}
    return {}

def inspect(event: dict, workspace: Path) -> str|None:
    name=event.get("tool_name",""); data=event.get("tool_input") or {}
    for field in FILE_FIELDS.get(name,[]):
        value=data.get(field)
        if not isinstance(value,str):
            continue
        if not inside(value,workspace):
            return f"Blocked {name}: {field} must stay inside {workspace}"
        if name in WRITE_TOOLS and under_successful_ops(value,workspace):
            return f"Blocked {name}: {SUCCESSFUL_OPS}/ is a read-only reference bank"
    if name!="Bash": return None
    command=str(data.get("command", ""))
    if "\x00" in command or "\n" in command: return "Blocked Bash: multiline/NUL commands are outside the experiment policy"
    if SHELL_META_PATH.search(command): return "Blocked Bash: parent/home/environment-relative paths are not allowed"
    if SENSITIVE_ABS.search(command): return "Blocked Bash: sensitive absolute paths are not allowed"
    if INLINE_CODE.search(command): return "Blocked Bash: inline interpreter code can bypass workspace file controls; write and run a workspace script instead"
    if DISCOVERY.search(command): return "Blocked Bash: filesystem discovery outside the workspace is not allowed"
    try: tokens=shlex.split(command, posix=True)
    except ValueError: return "Blocked Bash: command could not be safely parsed"
    for token in tokens:
        if token.startswith("/") and not inside(token,workspace):
            # Executables and the read-only CANN toolchain are required for builds.
            if token.startswith(("/usr/bin/","/bin/","/usr/local/Ascend/")): continue
            return f"Blocked Bash: external absolute path is not allowed: {token[:120]}"
    return None

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workspace",type=Path,required=True)
    a=p.parse_args()
    event=json.load(sys.stdin); workspace=a.workspace.resolve()
    reason=inspect(event,workspace)
    print(json.dumps(decision(reason)))
if __name__=="__main__": main()
