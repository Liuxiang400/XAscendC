"""AscendC C++/header text utilities, diffing, comment stripping, and brace balance."""
from __future__ import annotations

import difflib
import re
from typing import Mapping, Sequence

_API_STRONG_TOKENS = frozenset({
    "DataCopyPad",
    "DataCopyExtParams",
    "DataCopyPadExtParams",
    "TILING_DATA_FIELD_DEF",
    "GET_TILING_DATA",
    "REGISTER_TILING_DATA_CLASS",
    "SetTilingData",
    "ACLRT_LAUNCH_KERNEL",
    "TORCH_LIBRARY",
    "TORCH_LIBRARY_IMPL",
    "GetSysWorkSpacePtr",
    "PipeBarrier",
    "SetFlag",
    "WaitFlag",
    "WholeReduceMax",
    "WholeReduceMin",
    "WholeReduceSum",
    "ReduceSum",
    "ReduceMax",
    "ReduceMin",
    "SetAtomicAdd",
    "RoundMode",
    "LocalTensor<float>",
    "Brcb",
    "GatherMask",
    "Compare(",
    "Select(",
})


def compute_unified_cpp_diff(
    parent_files: Mapping[str, str],
    child_files: Mapping[str, str],
    max_chars: int = 24000,
) -> str:
    """Compute a unified diff across all .cpp/.h files between parent and child."""
    hunks: list[str] = []
    for name in sorted(set(parent_files) | set(child_files)):
        if not name.endswith((".cpp", ".h")):
            continue
        old_text = parent_files.get(name, "")
        new_text = child_files.get(name, "")
        if old_text == new_text:
            continue
        diff_lines = list(difflib.unified_diff(
            old_text.splitlines(),
            new_text.splitlines(),
            fromfile=f"a/{name}",
            tofile=f"b/{name}",
            n=2,
            lineterm="",
        ))
        if diff_lines:
            hunks.extend(diff_lines)
    if not hunks:
        return ""
    text = "\n".join(hunks)
    if len(text) > max_chars:
        compact = "\n".join(
            line for line in hunks if line.startswith(("---", "+++", "@@", "+", "-"))
        )
        return (compact or text)[:max_chars]
    return text[:max_chars]


_CPP_COMMENT_OR_STR_RE = re.compile(
    r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|//[^\n]*|/\*[\s\S]*?\*/'
)
_MD_FILE_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:/data/|file://)[^)]*(?:\)|$)")


def _strip_cpp_comments(text: str) -> str:
    """Strip C/C++ line and block comments while preserving string literals."""
    return _CPP_COMMENT_OR_STR_RE.sub(lambda m: m.group(1) or " ", str(text or ""))


def _strip_markdown_file_links(text: str) -> str:
    """Replace internal /data/ or file:// markdown links with bare backticked names."""
    return _MD_FILE_LINK_RE.sub(r"`\1`", str(text or ""))


def _is_unified_diff(text: str) -> bool:
    """Return True if text looks like a unified diff rather than raw C/C++ source."""
    s = str(text or "")
    return "--- a/" in s or "+++ b/" in s or "@@ " in s


def extract_kernel_code_snippet(
    files: Mapping[str, str],
    *,
    keywords: Sequence[str] = (),
    min_lines: int = 12,
    max_lines: int = 45,
    max_chars: int = 1600,
) -> str:
    """Select a focused 10-45 line code window from .cpp/.h files."""
    if not files:
        return ""
    default_tokens = (
        "Process(", "Compute(", "CopyIn(", "CopyOut(",
        "TILING_DATA_FIELD_DEF", "DataCopyPad", "Cast(", "Reduce",
        "PipeBarrier", "SetFlag", "WholeReduce", "Compare(", "Select(",
    )
    tokens = tuple(keywords) + default_tokens
    best_score = -1
    best_entry: tuple[str, list[str], int] | None = None
    for name in sorted(files):
        text = str(files[name] or "")
        lines = text.splitlines()
        if not lines:
            continue
        is_kernel = "kernel" in name.lower()
        is_tiling = "tiling" in name.lower() or "host" in name.lower()
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if not stripped or stripped.startswith("#include"):
                continue
            score = 10 if is_kernel else (4 if is_tiling else 1)
            for tok in tokens:
                if tok.lower() in line.lower():
                    score += 12 if tok in keywords else 5
            if score > best_score:
                best_score = score
                best_entry = (name, lines, idx)
    if best_entry is None:
        name = sorted(files)[0]
        lines = str(files[name] or "").splitlines()
        anchor = 0
    else:
        name, lines, anchor = best_entry

    if not lines:
        return ""
    total = len(lines)
    if total <= max_lines:
        start, end = 0, total
    else:
        target = min(max_lines, max(min_lines, 28))
        start = max(0, anchor - 4)
        end = start + target
        if end > total:
            end = total
            start = max(0, end - target)

    window = lines[start:end]
    header = f"// file: {name} (L{start + 1}-L{end})"
    body = "\n".join(window).strip("\n")
    snippet = f"{header}\n{body}"
    if len(snippet) > max_chars:
        clipped: list[str] = []
        used = len(header) + 1
        for line in window:
            if used + len(line) + 1 > max_chars:
                break
            clipped.append(line)
            used += len(line) + 1
        snippet = f"{header}\n" + "\n".join(clipped)
    return snippet[:max_chars]


_CPP_STR_LITERAL_RE = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
_CPP_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b")
_CPP_KEYWORDS = frozenset({
    "auto", "bool", "break", "case", "char", "class", "const", "constexpr",
    "continue", "default", "double", "else", "enum", "extern", "false", "float",
    "for", "goto", "if", "inline", "int", "int8_t", "int16_t", "int32_t", "int64_t",
    "long", "namespace", "nullptr", "private", "protected", "public", "return",
    "short", "signed", "sizeof", "static", "static_cast", "struct", "switch",
    "template", "this", "true", "typedef", "typename", "uint8_t", "uint16_t",
    "uint32_t", "uint64_t", "unsigned", "using", "virtual", "void", "while",
    "__aicore__", "__global__", "__gm__", "size_t", "file", "omitted", "lines",
    "skeleton", "bounded",
})
_SKELETON_PRIMITIVE_RE = re.compile(
    r"\b(?:DataCopyPad|DataCopy|DataCopyExtParams|DataCopyPadExtParams|Cast|PipeBarrier|"
    r"SetFlag|WaitFlag|Sync|WholeReduceMax|WholeReduceMin|WholeReduceSum|ReduceSum|"
    r"ReduceMax|ReduceMin|SetAtomicAdd|SetAtomicNone|Brcb|GatherMask|Gather|Compare|"
    r"Select|Duplicate|InitBuffer|AllocTensor|FreeTensor|EnQue|DeQue|GET_TILING_DATA|"
    r"TILING_DATA_FIELD_DEF|REGISTER_TILING_DATA_CLASS|SetTilingData|ACLRT_LAUNCH_KERNEL|"
    r"GetSysWorkSpacePtr|GetBlockIdx|GetBlockNum|Exp|Sqrt|Rsqrt|Muls|Adds|Mul|Add|Sub|Div|"
    r"LocalTensor|GlobalTensor|TBuf|TQue|TPipe|Matmul|Mmad)\b"
)
_LOCAL_DECL_RE = re.compile(
    r"\b(?:LocalTensor|GlobalTensor|TBuf|TQue|TPipe|GET_TILING_DATA|constexpr|DataCopyExtParams)\b"
)
_CPP_FUNC_HEADER_RE = re.compile(
    r"^\s*(?:template\s*<[^>]+>\s*)?"
    r"(?:extern\s+\"C\"\s+)?"
    r"(?:(?:__global__|__aicore__|inline|static|virtual|constexpr|const)\s+)*"
    r"(?:[A-Za-z_][\w:<>,\s\*&]*?)\s+"
    r"([A-Za-z_]\w*(?:::[A-Za-z_]\w*)?)\s*\([^;]*$"
)
_CPP_CLASS_RE = re.compile(r"^\s*(?:class|struct)\s+([A-Za-z_]\w*)\b")
_TILING_MACRO_RE = re.compile(r"^\s*BEGIN_TILING_DATA_DEF\s*\(\s*([A-Za-z_]\w*)\s*\)")
_TORCH_IMPL_RE = re.compile(r"^\s*TORCH_LIBRARY(?:_IMPL)?\s*\(\s*([A-Za-z0-9_,\s]+)\)")
_PY_DEF_RE = re.compile(r"^\s*def\s+([A-Za-z_]\w*)\s*\(")
_DANGLING_END_RE = re.compile(r"(?:\.\.\.|[,(+\-*=]|&&|\|\||::|->)\s*$")


def _strip_comments_and_strings(text: str) -> str:
    no_comments = _strip_cpp_comments(text)
    return _CPP_STR_LITERAL_RE.sub('""', no_comments)


def _brace_paren_balance(text: str) -> tuple[int, int, int]:
    """Return (brace_delta, paren_delta, min_brace_depth) ignoring comments and strings."""
    cleaned = _strip_comments_and_strings(text)
    brace = 0
    paren = 0
    min_brace = 0
    for ch in cleaned:
        if ch == "{":
            brace += 1
        elif ch == "}":
            brace -= 1
            if brace < min_brace:
                min_brace = brace
        elif ch == "(":
            paren += 1
        elif ch == ")":
            paren -= 1
    return brace, paren, min_brace


def _line_code_only(line: str) -> str:
    return _CPP_STR_LITERAL_RE.sub('""', _CPP_COMMENT_OR_STR_RE.sub(lambda m: m.group(1) or " ", line))


def _file_manifest_priority(name: str) -> tuple[int, str]:
    low = str(name or "").lower()
    is_cpp = low.endswith(".cpp")
    is_h = low.endswith(".h") or low.endswith(".hpp")
    if ("op_kernel" in low or "/kernel" in low) and is_cpp:
        return (0, name)
    if ("op_kernel" in low or "/kernel" in low) and is_h:
        return (1, name)
    if "op_host" in low and (is_h or is_cpp):
        return (2, name)
    if "op_plugin" in low and is_cpp:
        return (3, name)
    if low.endswith("cann_bench/__init__.py") or low == "__init__.py":
        return (4, name)
    if "csrc/ops/" in low and low.endswith("cmakelists.txt"):
        return (5, name)
    if is_cpp:
        return (6, name)
    if is_h:
        return (7, name)
    if low in {"cmakelists.txt", "build.sh", "setup.py"}:
        return (8, name)
    return (9, name)


def _file_manifest_role(name: str) -> str:
    low = str(name or "").lower()
    if "op_kernel" in low or "/kernel" in low or low.startswith("kernel"):
        return "kernel"
    if "op_host" in low or "tiling" in low:
        return "host"
    if "op_plugin" in low or "extension.cpp" in low:
        return "plugin"
    if low.endswith(".py") and "setup.py" not in low:
        return "entry"
    if low.endswith(("cmakelists.txt", ".cmake", "build.sh", "setup.py")):
        return "build"
    return "other"

