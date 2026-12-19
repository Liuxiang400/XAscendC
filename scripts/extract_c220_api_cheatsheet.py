#!/usr/bin/env python3
"""Extract a compact, deterministic AscendC dav_c220 API cheatsheet from SDK headers."""
from __future__ import annotations

import argparse
from collections import defaultdict
import io
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path

DEFAULT_INCLUDE_ROOT = Path("/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/ascendc/include/basic_api")
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "control_plane" / "prompts" / "knowledge" / "c220-api-cheatsheet.md"
DEFAULT_VEC_MATH_OUTPUT = Path(__file__).resolve().parents[1] / "control_plane" / "prompts" / "knowledge" / "c220-vec-math-cheatsheet.md"
MAX_CHEATSHEET_BYTES = 4095

TARGET_APIS: tuple[str, ...] = (
    "Compare", "CompareScalar", "Select", "Gather", "GatherMask",
    "Sort32", "MrgSort", "MrgSort4", "DataCopyPad", "Cast",
    "Min", "Max", "ShiftLeft", "ShiftRight", "And", "Or", "Xor", "Not", "Adds", "Muls",
)

IMPL_TO_API: dict[str, str] = {
    name: api
    for api, names in {
        "Compare": ("Compare", "CompareCompute", "VcmpvImpl", "VcmpImpl"),
        "CompareScalar": ("CompareScalar", "CompareScalarCompute", "VcmpvsImpl"),
        "Select": ("Select", "SelectCal", "VselImpl"),
        "Gather": ("Gather", "GatherImpl"),
        "GatherMask": ("GatherMask", "GatherMaskImpl", "GatherMaskCal"),
        "Sort32": ("Sort32",),
        "MrgSort": ("MrgSort", "MrgSortCal"),
        "MrgSort4": ("MrgSort4", "Vmrgsort4Cal"),
        "DataCopyPad": (
            "DataCopyPad", "DataCopyPadGm2UBImpl", "DataCopyPadUB2GMImpl",
            "DataCopyPadGM2L1Impl", "DataCopyPadL12GMImpl", "DataCopyPadUB2L1Impl",
        ),
        "Cast": ("Cast", "CastImpl", "CastIntrinsicsImpl"),
        "Min": ("Min", "MinImpl", "MinIntrinsicsImpl"),
        "Max": ("Max", "MaxImpl", "MaxIntrinsicsImpl"),
        "ShiftLeft": ("ShiftLeft", "ShiftLeftImpl", "ShiftLeftIntrinsicsImpl"),
        "ShiftRight": ("ShiftRight", "ShiftRightImpl", "ShiftRightIntrinsicsImpl"),
        "And": ("And", "AndImpl", "AndIntrinsicsImpl"),
        "Or": ("Or", "OrImpl", "OrIntrinsicsImpl"),
        "Not": ("Not", "NotImpl", "NotIntrinsicsImpl"),
        "Adds": ("Adds", "AddsImpl", "AddsIntrinsicsImpl"),
        "Muls": ("Muls", "MulsImpl", "MulsIntrinsicsImpl"),
    }.items()
    for name in names
}

_DECL_MARKER_RE = re.compile(r"__aicore__\s+inline\b")
_SUPPORT_TYPE_RE = re.compile(r"(!?)\s*SupportType\s*<\s*([^;()]+?)\s*>\s*\(")
_NOT_SUPPORT_RE = re.compile(r'ASCENDC_REPORT_NOT_SUPPORT\s*\([^,]+,\s*"([^"]+)"')
_STRUCT_NAME_SET = frozenset({
    "DataCopyExtParams", "DataCopyPadExtParams", "MrgSortSrcList",
    "MrgSort4Info", "BrcbRepeatParams", "DataCopyParams",
})

VEC_MATH_APIS: tuple[str, ...] = (
    "ReduceMax", "ReduceMin", "ReduceSum", "WholeReduceMax", "WholeReduceMin",
    "WholeReduceSum", "BlockReduceMax", "BlockReduceSum", "CreateVecIndex",
    "Duplicate", "Brcb", "Exp", "Ln", "Sqrt", "Rsqrt", "Reciprocal",
    "Abs", "Axpy", "Tanh", "Sigmoid", "ClampMax", "ClampMin",
)

ADV_HEADER_RELPATHS: tuple[str, ...] = ("math/tanh.h", "math/clamp.h", "activation/sigmoid.h")


def _strip_comments(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        token = match.group(0)
        return "\n" * token.count("\n") if token.startswith("/*") else ""

    return re.sub(r"//[^\n]*|/\*.*?\*/", repl, text, flags=re.S)


def _eval_arch_condition(expr: str) -> bool:
    if "__NPU_ARCH__" not in expr:
        return True
    if "2201" in expr:
        return True
    nums = re.findall(r"\b\d{4}\b", expr)
    if nums and "!=" in expr and "==" not in expr:
        return True
    return False


def _preprocess_c220(text: str) -> str:
    stripped = _strip_comments(text)
    raw_lines = stripped.splitlines()
    joined: list[str] = []
    idx = 0
    while idx < len(raw_lines):
        line = raw_lines[idx]
        while line.rstrip().endswith("\\") and idx + 1 < len(raw_lines):
            idx += 1
            line = line.rstrip()[:-1] + " " + raw_lines[idx].lstrip()
        joined.append(line)
        idx += 1

    out: list[str] = []
    stack: list[tuple[bool, bool]] = []
    for line in joined:
        s = line.strip()
        if s.startswith("#if ") or s.startswith("#ifdef ") or s.startswith("#ifndef "):
            parent_active = all(item[0] for item in stack)
            cond = _eval_arch_condition(s[3:]) if s.startswith("#if ") else True
            stack.append((parent_active and cond, cond))
            continue
        if s.startswith("#elif "):
            if stack:
                _, taken = stack.pop()
                parent_active = all(item[0] for item in stack)
                cond = (not taken) and _eval_arch_condition(s[6:])
                stack.append((parent_active and cond, taken or cond))
            continue
        if s.startswith("#else"):
            if stack:
                _, taken = stack.pop()
                parent_active = all(item[0] for item in stack)
                stack.append((parent_active and (not taken), True))
            continue
        if s.startswith("#endif"):
            if stack:
                stack.pop()
            continue
        if all(item[0] for item in stack):
            out.append(line)
    return "\n".join(out)


def _balanced_span(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    pos = open_idx
    while pos < len(text):
        ch = text[pos]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return pos
        pos += 1
    return -1


def _extract_preceding_template(text: str, marker_start: int) -> str:
    prefix = text[:marker_start].rstrip()
    if not prefix.endswith(">"):
        return ""
    depth = 0
    pos = len(prefix) - 1
    while pos >= 0:
        ch = prefix[pos]
        if ch == ">":
            depth += 1
        elif ch == "<":
            depth -= 1
            if depth == 0:
                before = prefix[:pos].rstrip()
                if before.endswith("template"):
                    return prefix[before.rfind("template") :]
                return ""
        pos -= 1
    return ""


def _split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for i, ch in enumerate(text):
        if ch in "<([":
            depth += 1
        elif ch in ">)]":
            depth -= 1
        elif ch == "," and depth == 0:
            item = text[start:i].strip()
            if item:
                parts.append(item)
            start = i + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _compact_template_args(tpl: str) -> str:
    if not tpl:
        return ""
    lt = tpl.find("<")
    gt = tpl.rfind(">")
    if lt == -1 or gt == -1:
        return ""
    parts = _split_top_level_commas(tpl[lt + 1 : gt])
    kept: list[str] = []
    for part in parts:
        if "enable_if" in part:
            continue
        cleaned = " ".join(part.replace("typename ", "").split())
        cleaned = re.sub(r"\s*=\s*", "=", cleaned)
        if cleaned == "bool isSetMask=true":
            continue
        kept.append(cleaned)
    return f"<{', '.join(kept)}>" if kept else ""


def _abbreviate_sig(tpl: str, name: str, params_raw: str) -> tuple[str, str]:
    params = " ".join(params_raw.split())
    params = re.sub(r"\s*&\s*", "& ", params).replace(" ,", ",").strip()
    params = re.sub(r"\s+", " ", params)
    params = re.sub(r"\bconst LocalTensor<([^>]+)>\&\s*", r"LT<\1> ", params)
    params = re.sub(r"\bconst GlobalTensor<([^>]+)>\&\s*", r"GT<\1> ", params)
    params = params.replace("const BinaryRepeatParams&", "BRP")
    params = params.replace("const UnaryRepeatParams&", "URP")
    params = re.sub(
        r"\bconst ((?:DataCopy\w*|MrgSort\w*|BrcbRepeatParams|Nd2NzParams|GatherMaskParams)(?:<[^>]+>)?)\&\s*",
        r"\1 ",
        params,
    )
    params = re.sub(r"\bconst (uint\d+_t|int\d+_t|bool|T|RoundMode)(?:\s*\&)?\s+", r"\1 ", params)
    params = params.replace("const uint64_t mask[]", "uint64_t mask[]")
    params = params.replace("const uint64_t mask", "uint64_t mask")
    params = params.replace("LocalTensor<uint8_t>& sharedTmpBuffer", "LT<uint8_t> tmp")
    params = params.replace("LT<uint8_t> sharedTmpBuffer", "LT<uint8_t> tmp")
    params = params.replace("LT<T> sharedTmpBuffer", "LT<T> tmp")
    params = params.replace("ReduceOrder order=ReduceOrder::ORDER_VALUE_INDEX", "ReduceOrder order=ORDER_VALUE_INDEX")
    params = re.sub(r"\s*=\s*", "=", params)
    params = re.sub(r"\s+", " ", params).strip()
    t_args = _compact_template_args(tpl)
    if t_args == "<T>":
        t_args = ""
    sig = f"{name}{t_args}({params})"
    shape_key = re.sub(r"\buint64_t mask\[\]", "uint64_t mask", sig)
    shape_key = re.sub(r"\bint32_t mask\b", "uint64_t mask", shape_key)
    shape_key = shape_key.replace("DataCopyExtParams", "DataCopyParams")
    shape_key = shape_key.replace("DataCopyPadExtParams<T>", "DataCopyPadParams")
    shape_key = re.sub(r"\bLT<T> src1\b", "T src1", shape_key)
    shape_key = re.sub(r"<T,\s*U,\s*GatherMaskMode", "<T, GatherMaskMode", shape_key)
    shape_key = re.sub(r"\bLT<U> src1Pattern\b", "uint8_t src1Pattern", shape_key)
    return sig, shape_key


def _merge_sig_pair(existing: str, sig: str) -> str:
    merged = existing
    if "mask[]" in sig and "mask[]" not in merged:
        merged = re.sub(r"\b(?:uint64_t|int32_t) mask\b", "uint64_t mask[]|mask", merged)
    elif "mask[]" in merged and "mask[]" not in sig:
        merged = re.sub(r"\buint64_t mask\[\](?!\|)", "uint64_t mask[]|mask", merged)
    if "DataCopyExtParams" in sig and "DataCopyExtParams" not in merged:
        merged = merged.replace("DataCopyParams", "DataCopy[Ext]Params")
        merged = merged.replace("DataCopyPadParams", "DataCopyPad[Ext]Params<T>")
    if "LT<T> src1" in merged and "LT<T> src1" not in sig and "T src1" in sig:
        merged = merged.replace("LT<T> src1", "(LT<T>|T) src1")
    elif "LT<T> src1" in sig and "LT<T> src1" not in merged and "T src1" in merged:
        merged = merged.replace("T src1", "(LT<T>|T) src1")
    if "LT<U> src1Pattern" in merged and "uint8_t src1Pattern" in sig:
        merged = merged.replace("LT<U> src1Pattern", "(LT<U>|uint8_t) src1Pattern")
        merged = merged.replace("<T, U, GatherMaskMode", "<T, [U,] GatherMaskMode")
    elif "uint8_t src1Pattern" in merged and "LT<U> src1Pattern" in sig:
        merged = merged.replace("uint8_t src1Pattern", "(LT<U>|uint8_t) src1Pattern")
        merged = merged.replace("<T, GatherMaskMode", "<T, [U,] GatherMaskMode")
    return merged


def _resolve_header_dirs(root: Path) -> tuple[Path, Path | None]:
    iface_dir = root / "interface" if (root / "interface").is_dir() else root
    adv_dir: Path | None = None
    if (root / "adv_api").is_dir():
        adv_dir = root / "adv_api"
    elif root.name == "basic_api" and (root.parent / "adv_api").is_dir():
        adv_dir = root.parent / "adv_api"
    return iface_dir, adv_dir


def _iter_aicore_decls(text: str):
    for m in _DECL_MARKER_RE.finditer(text):
        pos = m.end()
        while True:
            rest = text[pos:].lstrip()
            pm = re.match(r"^__(?:in|out|inout)_pipe__\s*\([^)]*\)", rest)
            if not pm:
                break
            pos = len(text) - len(rest) + pm.end()
        paren_open = text.find("(", pos)
        if paren_open == -1:
            continue
        head = " ".join(text[pos:paren_open].split())
        name_match = re.search(r"\b([A-Za-z_]\w*)$", head)
        if not name_match:
            continue
        paren_close = _balanced_span(text, paren_open, "(", ")")
        if paren_close == -1:
            continue
        yield m, name_match.group(1), paren_open, paren_close


def _scan_header_decls(
    headers: list[tuple[Path, bool]],
    target_apis: tuple[str, ...],
) -> dict[str, list[str]]:
    target_set = set(target_apis)
    sigs: dict[str, list[str]] = defaultdict(list)
    seen_shapes: dict[str, dict[str, int]] = defaultdict(dict)
    for header, allow_def in headers:
        text = _preprocess_c220(header.read_text(encoding="utf-8", errors="replace"))
        for m, name, paren_open, paren_close in _iter_aicore_decls(text):
            if name not in target_set:
                continue
            after = text[paren_close + 1 :].lstrip()
            if not after.startswith((";", "{") if allow_def else (";",)):
                continue
            tpl = _extract_preceding_template(text, m.start())
            if "enable_if" in tpl and "PrimT<T>" in tpl and re.search(r"Std::is_same<PrimT<T>,\s*U>", tpl):
                continue
            sig, shape_key = _abbreviate_sig(tpl, name, text[paren_open + 1 : paren_close])
            if shape_key in seen_shapes[name]:
                idx = seen_shapes[name][shape_key]
                sigs[name][idx] = _merge_sig_pair(sigs[name][idx], sig)
            else:
                seen_shapes[name][shape_key] = len(sigs[name])
                sigs[name].append(sig)
    return sigs


def _parse_interface_declarations(root: Path) -> tuple[dict[str, list[str]], set[str]]:
    iface_dir, _ = _resolve_header_dirs(root)
    headers = [(header, False) for header in sorted(iface_dir.glob("*.h"))]
    sigs = _scan_header_decls(headers, TARGET_APIS)

    micro_only: set[str] = set()
    micro_dir = iface_dir / "micro_api"
    if micro_dir.is_dir():
        micro_text = "\n".join(
            p.read_text(encoding="utf-8", errors="replace") for p in sorted(micro_dir.glob("*.h"))
        )
        for api in TARGET_APIS:
            if api not in sigs and re.search(rf"\b{api}\s*\(", micro_text):
                micro_only.add(api)
    return sigs, micro_only


def _parse_structs(root: Path) -> dict[str, list[str]]:
    structs: dict[str, list[str]] = {}
    iface_dir, _ = _resolve_header_dirs(root)
    for header in sorted(iface_dir.glob("kernel_struct_*.h")):
        text = _preprocess_c220(header.read_text(encoding="utf-8", errors="replace"))
        for m in re.finditer(r"(?:template\s*<[^>]*>\s*)?struct\s+([A-Za-z_]\w*)\s*\{", text):
            name = m.group(1)
            if name not in _STRUCT_NAME_SET:
                continue
            brace_open = text.find("{", m.start())
            brace_close = _balanced_span(text, brace_open, "{", "}")
            if brace_close == -1:
                continue
            body = text[brace_open + 1 : brace_close]
            no_methods = re.sub(
                r"__aicore__\s+[^{;]*?\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}",
                "",
                body,
            )
            no_methods = re.sub(r"\bunion\s*\{[^{}]*\}\s*;", "", no_methods)
            fields: list[str] = []
            for stmt in no_methods.split(";"):
                s = " ".join(stmt.split())
                if not s or s.startswith("union") or "(" in s:
                    continue
                s = re.sub(r"\s*=\s*[^;]+$", "", s)
                fields.append(s)
            if fields:
                structs[name] = [re.sub(r"\bLocalTensor<([^>]+)>", r"LT<\1>", f) for f in fields]
    return structs


def _parse_support_type_expr(raw: str) -> tuple[str, list[str]]:
    items = _split_top_level_commas(raw)
    if not items:
        return "", []
    param = items[0]
    types = [t for t in items[1:] if not t.startswith("Tuple<")]
    return param, types


def _parse_c220_constraints(root: Path) -> dict[str, dict[str, object]]:
    info: dict[str, dict[str, object]] = defaultdict(
        lambda: {
            "support_by_source": defaultdict(list),
            "not_supported": set(),
            "notes": set(),
            "cast_pairs": defaultdict(list),
        }
    )

    impl_files: list[tuple[str, Path]] = []
    impl_dir = root / "impl"
    c220_dir = impl_dir / "dav_c220"
    if impl_dir.is_dir():
        for p in sorted(impl_dir.glob("*_intf_impl.h")):
            impl_files.append(("intf_impl", p))
    if c220_dir.is_dir():
        for p in sorted(c220_dir.glob("*.h")):
            impl_files.append(("dav_c220", p))

    for source_kind, path in impl_files:
        text = _preprocess_c220(path.read_text(encoding="utf-8", errors="replace"))
        for _m, fn_name, paren_open, paren_close in _iter_aicore_decls(text):
            api = IMPL_TO_API.get(fn_name)
            if api is None:
                continue
            after = text[paren_close + 1 :].lstrip()
            if not after.startswith("{"):
                continue
            brace_open = text.find("{", paren_close + 1)
            brace_close = _balanced_span(text, brace_open, "{", "}")
            if brace_close == -1:
                continue
            params_text = " ".join(text[paren_open + 1 : paren_close].split())
            body = text[brace_open + 1 : brace_close]
            entry = info[api]

            if fn_name == "CastIntrinsicsImpl" and source_kind == "dav_c220":
                pair_m = re.match(
                    r"__ubuf__\s+([A-Za-z0-9_]+)\s*\*\s*dst\s*,\s*__ubuf__\s+([A-Za-z0-9_]+)\s*\*\s*src\b",
                    params_text,
                )
                if pair_m and not _NOT_SUPPORT_RE.search(body):
                    dst_t, src_t = pair_m.group(1), pair_m.group(2)
                    if dst_t not in entry["cast_pairs"][src_t]:
                        entry["cast_pairs"][src_t].append(dst_t)

            for ns_m in _NOT_SUPPORT_RE.finditer(body):
                entry["not_supported"].add(ns_m.group(1))

            is_l2 = fn_name.endswith("Impl") and ("count" in params_text or "calCount" in params_text)
            level_tag = f"{source_kind}_l2" if (source_kind == "dav_c220" and is_l2) else source_kind

            for st_m in _SUPPORT_TYPE_RE.finditer(body):
                if st_m.group(1) == "!":
                    continue
                param, types = _parse_support_type_expr(st_m.group(2))
                if not types:
                    continue
                role = "dst" if "Dst" in param or param == "U" else "src"
                if api == "Select" and param == "U":
                    role = "selMask"
                elif api == "Select" and param == "T":
                    role = "dst/src"
                bucket = entry["support_by_source"][(level_tag, role)]
                for t in types:
                    if t not in bucket:
                        bucket.append(t)

            if api in ("Compare", "CompareScalar") and "CMPMODE::EQ" in body and "int32_t" in body:
                entry["notes"].add("int32_t:CMPMODE::EQ")
            if api in ("MrgSort", "MrgSort4") and "validBit == 3 || params.validBit == 7 || params.validBit == 15" in body:
                entry["notes"].add("validBit in {3,7,15}")
            if api == "GatherMask":
                if "when src1Pattern is uint16_t tensor" in body:
                    entry["notes"].add("pattern uint16_t->16b T; uint32_t->32b T")
                if "ASCENDC_CHECK_VALUE_RANGE(src1Pattern, 1, 7" in body:
                    entry["notes"].add("scalar pattern 1..7")
    return info


def _summarize_dtypes(entry: dict[str, object], role: str) -> str:
    by_src: dict[tuple[str, str], list[str]] = entry["support_by_source"]  # type: ignore[assignment]
    l0 = by_src.get(("dav_c220", role)) or by_src.get(("intf_impl", role)) or []
    l2 = by_src.get(("dav_c220_l2", role)) or []
    if l0 and l2 and set(l2) - set(l0):
        extra = "/".join(t for t in l2 if t not in l0)
        return f"L0:{'/'.join(l0)};L2:+{extra}"
    return "/".join(l0 or l2)


def _format_notes(api: str, entry: dict[str, object]) -> str:
    notes: list[str] = []
    if api == "Cast":
        cast_pairs: dict[str, list[str]] = entry.get("cast_pairs", {})  # type: ignore[assignment]
        if cast_pairs:
            parts = [f"{src}->{{{','.join(dsts)}}}" for src, dsts in sorted(cast_pairs.items())]
            notes.append(";".join(parts))
    else:
        src_s = _summarize_dtypes(entry, "src")
        dst_s = _summarize_dtypes(entry, "dst")
        dst_src_s = _summarize_dtypes(entry, "dst/src")
        sel_s = _summarize_dtypes(entry, "selMask")
        if dst_src_s:
            notes.append(f"T:{dst_src_s}")
        elif src_s and dst_s:
            notes.append(f"src:{src_s};dst:{dst_s}")
        elif src_s:
            notes.append(f"T:{src_s}")
        if sel_s:
            notes.append(f"U:{sel_s}")

    for n in sorted(entry.get("notes", ())):  # type: ignore[arg-type]
        notes.append(n)

    not_sup = sorted(entry.get("not_supported", ()))  # type: ignore[arg-type]
    if api == "MrgSort4" and any("MrgSort4" in item for item in not_sup):
        return "dav_c220 unsupported; use MrgSort"
    if api == "DataCopyPad" and not_sup:
        notes.append("GM<->UB only;L1/A1/B1/C1 unsupported")
    return "; ".join(notes)


def _compact_param_tail(sig: str) -> str:
    sig = sig.replace("uint64_t mask[]|mask, uint8_t repeatTime, BRP repeatParams", "L0(BRP)")
    sig = sig.replace("uint64_t mask[]|mask, uint8_t repeatTime, URP repeatParams", "L0(URP)")
    return sig


def _factor_sig_tails(sigs: tuple[str, ...]) -> tuple[str, ...]:
    """Combine overloads sharing the longest common prefix (>= 4 args or all-but-1)."""
    if len(sigs) < 2:
        return sigs
    parsed: list[tuple[str, str]] = []
    for sig in sigs:
        open_p = sig.find("(")
        if open_p == -1 or not sig.endswith(")"):
            return sigs
        parsed.append((sig[: open_p + 1], sig[open_p + 1 : -1]))

    out: list[str] = []
    used = [False] * len(parsed)
    for i, (head_i, body_i) in enumerate(parsed):
        if used[i]:
            continue
        args_i = _split_top_level_commas(body_i)
        best_prefix = 0
        matched_indices: list[int] = [i]
        for j in range(i + 1, len(parsed)):
            if used[j] or parsed[j][0] != head_i:
                continue
            args_j = _split_top_level_commas(parsed[j][1])
            k = 0
            while k < min(len(args_i), len(args_j)) and args_i[k] == args_j[k]:
                k += 1
            if k >= 2 and (k >= len(args_i) - 1 or k >= len(args_j) - 1):
                if best_prefix == 0:
                    best_prefix = k
                else:
                    best_prefix = min(best_prefix, k)
                matched_indices.append(j)
        if len(matched_indices) > 1 and best_prefix >= 2:
            prefix = ", ".join(args_i[:best_prefix])
            tails = []
            for idx in matched_indices:
                used[idx] = True
                args_idx = _split_top_level_commas(parsed[idx][1])
                tails.append(", ".join(args_idx[best_prefix:]))
            out.append(f"{head_i}{prefix}, {{{'|'.join(tails)}}})")
        else:
            used[i] = True
            out.append(sigs[i])
    return tuple(out)


def _group_entries(
    entries: list[tuple[str, str, tuple[str, ...], list[str]]],
) -> list[tuple[list[str], str, tuple[str, ...], list[str]]]:
    grouped: list[tuple[list[str], str, tuple[str, ...], list[str]]] = []
    index_by_key: dict[tuple[str, tuple[str, ...]], int] = {}
    for api, notes_str, norm_sigs, extra_lines in entries:
        key = (notes_str, norm_sigs)
        if norm_sigs and not extra_lines and key in index_by_key:
            grouped[index_by_key[key]][0].append(api)
        else:
            if norm_sigs and not extra_lines:
                index_by_key[key] = len(grouped)
            grouped.append(([api], notes_str, norm_sigs, extra_lines))
    return grouped


def _append_grouped_lines(
    lines: list[str],
    grouped: list[tuple[list[str], str, tuple[str, ...], list[str]]],
    *,
    clean_empty: bool = False,
) -> None:
    for apis, notes_str, norm_sigs, extra_lines in grouped:
        op_label = "/".join(apis)
        header = f"- {op_label}" + (f" [{notes_str}]" if notes_str else "")
        if not norm_sigs:
            lines.append(header)
            continue
        sigs = [s.replace("{OP}", op_label) for s in norm_sigs]
        if clean_empty:
            sigs = [_clean_empty_tail_alts(s) for s in sigs]
        lines.append(f"{header}: `{'; '.join(sigs)}`")
        lines.extend(f"  - `{ex}`" for ex in extra_lines)


def render_cheatsheet(root: Path) -> str:
    sigs, micro_only = _parse_interface_declarations(root)
    structs = _parse_structs(root)
    constraints = _parse_c220_constraints(root)

    entries: list[tuple[str, str, tuple[str, ...], list[str]]] = []
    for api in TARGET_APIS:
        if api in micro_only:
            entries.append((api, "MicroAPI only;no AscendC::LocalTensor", (), []))
            continue
        api_sigs = sigs.get(api, [])
        if not api_sigs:
            continue
        notes_str = _format_notes(api, constraints.get(api, {}))
        norm_sigs = _factor_sig_tails(
            tuple(_compact_param_tail(re.sub(rf"^{re.escape(api)}\b", "{OP}", s)) for s in api_sigs)
        )
        struct_names = (
            ("MrgSortSrcList", "MrgSort4Info") if api == "MrgSort"
            else ("DataCopyExtParams", "DataCopyPadExtParams") if api == "DataCopyPad"
            else ()
        )
        extra_lines = [f"{sn}: {', '.join(structs[sn])}" for sn in struct_names if sn in structs]
        entries.append((api, notes_str, norm_sigs, extra_lines))

    lines: list[str] = [
        "# AscendC dav_c220 (910B) API Cheatsheet",
        "From `basic_api/interface/` & `impl/dav_c220/` (`__NPU_ARCH__==2201`); check before grepping.",
        "Args `const&` unless mutable; `LT<T>`=`LocalTensor<T>`; `GT<T>`=`GlobalTensor<T>`; `BRP`=`BinaryRepeatParams`; `URP`=`UnaryRepeatParams`; `L0(P)`=`uint64_t mask[]|mask, uint8_t repeatTime, P repeatParams` (`isSetMask=true`).",
        "",
    ]
    _append_grouped_lines(lines, _group_entries(entries))
    return "\n".join(lines).rstrip() + "\n"


def _fetch_remote_headers(ssh_host: str, remote_root: str, dest: Path) -> Path:
    remote_cmd = (
        f"cd {remote_root} && "
        "tar -czhf - interface impl/dav_c220 $(ls impl/*_intf_impl.h 2>/dev/null || true)"
    )
    cmd = ["ssh", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=5", ssh_host, remote_cmd]
    last_err = ""
    for _ in range(2):
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode == 0:
            with tarfile.open(fileobj=io.BytesIO(proc.stdout), mode="r:gz") as archive:
                archive.extractall(dest, filter="data")
            return dest
        last_err = proc.stderr.decode("utf-8", errors="replace").strip()
    raise RuntimeError(f"failed to fetch headers from {ssh_host}: {last_err}")


def _collect_round_modes(iface_dir: Path, adv_dir: Path | None) -> list[str]:
    modes: set[str] = set()
    scan_paths = list(sorted(iface_dir.rglob("*.h")))
    if adv_dir is not None and adv_dir.is_dir():
        scan_paths.extend(adv_dir / rel for rel in ADV_HEADER_RELPATHS if (adv_dir / rel).is_file())
        if (adv_dir / "quantization").is_dir():
            scan_paths.extend(sorted((adv_dir / "quantization").glob("*.h")))
    for path in scan_paths:
        text = path.read_text(encoding="utf-8", errors="replace")
        modes.update(m.group(1) for m in re.finditer(r"\bRoundMode::(CAST_[A-Z0-9_]+)\b", text))
    return sorted(modes)


def _compact_vec_sig(sig: str) -> str:
    sig = re.sub(r"\bLocalTensor<([^>]+)>", r"LT<\1>", _compact_param_tail(sig))
    for old, new in (
        ("const int32_t& count", "int32_t count"),
        ("const T& scalarValue", "T scalarValue"),
        ("const U& scalarValue", "U scalarValue"),
        ("const T& firstValue", "T firstValue"),
        ("LT<T>& dst", "LT<T> dst"),
        ("LT<T> &dst", "LT<T> dst"),
        ("ReduceOrder::ORDER_VALUE_INDEX", "ORDER_VALUE_INDEX"),
        (", bool isReuseSource=false", ""),
    ):
        sig = sig.replace(old, new)
    return sig


def _clean_empty_tail_alts(sig: str) -> str:
    if "{|" in sig or "|}" in sig or "||" in sig:
        sig = re.sub(r"\{\|", "{", re.sub(r"\|\}", "}", re.sub(r"\|\|+", "|", sig)))
    return sig


def render_vec_math_cheatsheet(root: Path) -> str:
    iface_dir, adv_dir = _resolve_header_dirs(root)
    headers: list[tuple[Path, bool]] = [(h, False) for h in sorted(iface_dir.glob("*.h"))]
    if adv_dir is not None and adv_dir.is_dir():
        headers.extend((adv_dir / rel, True) for rel in ADV_HEADER_RELPATHS if (adv_dir / rel).is_file())
    sigs = _scan_header_decls(headers, VEC_MATH_APIS)
    structs = _parse_structs(root)
    round_modes = _collect_round_modes(iface_dir, adv_dir)

    entries: list[tuple[str, str, tuple[str, ...], list[str]]] = []
    for api in VEC_MATH_APIS:
        api_sigs = sigs.get(api, [])
        if not api_sigs:
            continue
        norm_sigs = _factor_sig_tails(
            tuple(_compact_vec_sig(re.sub(rf"^{re.escape(api)}\b", "{OP}", s)) for s in api_sigs)
        )
        extra = [f"BrcbRepeatParams: {', '.join(structs['BrcbRepeatParams'][:4])}"] if (api == "Brcb" and "BrcbRepeatParams" in structs) else []
        entries.append((api, "", norm_sigs, extra))

    lines: list[str] = [
        "# AscendC dav_c220 Vec/Math/Reduce API Cheatsheet",
        "Extracted from `basic_api/` & `adv_api/`; `LT<T>`=`LocalTensor<T>`, `URP`=`UnaryRepeatParams`, `L0(URP)`=`uint64_t mask[]|mask, uint8_t repeatTime, URP repeatParams`.",
        "",
    ]
    _append_grouped_lines(lines, _group_entries(entries), clean_empty=True)
    mode_str = "/".join(round_modes) if round_modes else "CAST_NONE/CAST_RINT"
    lines.append(
        f"- Cast RoundMode: header tokens `{mode_str}` (common: `CAST_NONE` promote/default, `CAST_RINT`/`CAST_ROUND`/`CAST_FLOOR`/`CAST_CEIL`/`CAST_TRUNC` float->int/narrow; verify installed enum)."
    )
    dc_fields = ", ".join(structs["DataCopyParams"][:4]) if "DataCopyParams" in structs and len(structs["DataCopyParams"]) >= 4 else "blockCount, blockLen, srcGap/srcStride, dstGap/dstStride"
    dcp_fields = ", ".join(structs["DataCopyExtParams"][:4]) if "DataCopyExtParams" in structs else "blockCount, blockLen, srcStride, dstStride"
    lines.append(
        f"- DataCopy vs DataCopyPad units: `DataCopy` (`DataCopyParams`: `{dc_fields}`) uses **32B blocks** (`L2`: `count` elems, 32B aligned); `DataCopyPad` (`DataCopyExtParams`: `{dcp_fields}`) uses **bytes** for `blockLen` and GM gap (`srcStride`/`dstStride`)."
    )
    return "\n".join(lines).rstrip() + "\n"


def _resolve_validated_root(include_root: Path) -> Path:
    resolved = include_root.expanduser().resolve(strict=True)
    if not (resolved / "interface").is_dir() and not list(resolved.glob("kernel_*.h")):
        raise FileNotFoundError(f"missing interface/ directory or headers under {resolved}")
    return resolved


def _check_max_bytes(text: str, max_bytes: int, label: str = "cheatsheet") -> str:
    size = len(text.encode("utf-8"))
    if size > max_bytes:
        raise ValueError(f"{label} exceeds max bytes ({size} > {max_bytes})")
    return text


def generate_cheatsheet(
    include_root: Path,
    *,
    ssh_host: str | None = None,
    max_bytes: int = MAX_CHEATSHEET_BYTES,
) -> str:
    if ssh_host:
        with tempfile.TemporaryDirectory(prefix="c220-headers-") as tmp:
            text = render_cheatsheet(_fetch_remote_headers(ssh_host, str(include_root), Path(tmp)))
    else:
        text = render_cheatsheet(_resolve_validated_root(include_root))
    return _check_max_bytes(text, max_bytes)


def generate_vec_math_cheatsheet(
    include_root: Path,
    *,
    max_bytes: int = MAX_CHEATSHEET_BYTES,
) -> str:
    return _check_max_bytes(
        render_vec_math_cheatsheet(_resolve_validated_root(include_root)),
        max_bytes,
        "vec-math cheatsheet",
    )


def _emit_output(text: str, out_path: Path) -> None:
    if str(out_path) == "-":
        print(text, end="")
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-root", type=Path, default=DEFAULT_INCLUDE_ROOT)
    parser.add_argument("--ssh-host", default=None, help="Optional SSH host holding --include-root.")
    parser.add_argument("--kind", choices=("core", "vec-math", "all"), default="core")
    parser.add_argument("--output", type=Path, default=None, help="Output markdown path or '-' for stdout.")
    parser.add_argument("--max-bytes", type=int, default=MAX_CHEATSHEET_BYTES)
    args = parser.parse_args(argv)

    if args.kind in ("core", "all"):
        out = args.output if (args.output is not None and args.kind == "core") else DEFAULT_OUTPUT
        _emit_output(generate_cheatsheet(args.include_root, ssh_host=args.ssh_host, max_bytes=args.max_bytes), out)
    if args.kind in ("vec-math", "all"):
        out = args.output if (args.output is not None and args.kind == "vec-math") else DEFAULT_VEC_MATH_OUTPUT
        _emit_output(generate_vec_math_cheatsheet(args.include_root, max_bytes=args.max_bytes), out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
