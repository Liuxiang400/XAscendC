"""Semantic C++ code skeleton extraction, validation, and importance-ranked file manifests."""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from control_plane.memory.handbook.code_utils import (
    _API_STRONG_TOKENS,
    _CPP_CLASS_RE,
    _CPP_IDENT_RE,
    _CPP_KEYWORDS,
    _DANGLING_END_RE,
    _LOCAL_DECL_RE,
    _PY_DEF_RE,
    _SKELETON_PRIMITIVE_RE,
    _TILING_MACRO_RE,
    _TORCH_IMPL_RE,
    _brace_paren_balance,
    _file_manifest_priority,
    _file_manifest_role,
    _is_unified_diff,
    _line_code_only,
    _strip_cpp_comments,
    extract_kernel_code_snippet,
)


def _extract_cpp_blocks(text: str) -> list[dict[str, Any]]:
    """Extract brace-balanced C++ function/macro blocks with 1-based line ranges."""
    lines = str(text or "").splitlines()
    total = len(lines)
    blocks: list[dict[str, Any]] = []
    in_block_comment = False

    # First capture BEGIN_TILING_DATA_DEF ... END_TILING_DATA_DEF blocks
    idx = 0
    while idx < total:
        m_tile = _TILING_MACRO_RE.match(lines[idx])
        if m_tile:
            start = idx
            end = idx
            while end < total and "END_TILING_DATA_DEF" not in lines[end]:
                end += 1
            if end < total:
                if end + 1 < total and "REGISTER_TILING_DATA_CLASS" in lines[end + 1]:
                    end += 1
                blocks.append({
                    "name": m_tile.group(1),
                    "kind": "tiling_macro",
                    "start_line": start + 1,
                    "end_line": end + 1,
                    "lines": lines[start : end + 1],
                })
                idx = end + 1
                continue
        idx += 1

    # Next scan brace-delimited function/method/kernel definitions
    code_lines: list[str] = []
    for raw in lines:
        out_chars: list[str] = []
        i = 0
        n = len(raw)
        in_str: str | None = None
        while i < n:
            ch = raw[i]
            nxt = raw[i + 1] if i + 1 < n else ""
            if in_block_comment:
                if ch == "*" and nxt == "/":
                    in_block_comment = False
                    i += 2
                else:
                    i += 1
                continue
            if in_str is not None:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == in_str:
                    in_str = None
                i += 1
                continue
            if ch == "/" and nxt == "/":
                break
            if ch == "/" and nxt == "*":
                in_block_comment = True
                i += 2
                continue
            if ch in ('"', "'"):
                in_str = ch
                i += 1
                continue
            out_chars.append(ch)
            i += 1
        code_lines.append("".join(out_chars))

    # Track enclosing class/struct names at depth 0/1
    depth = 0
    enclosing_class: list[tuple[int, str]] = []
    i = 0
    while i < total:
        raw = lines[i]
        code = code_lines[i]
        stripped = code.strip()
        if not stripped or stripped.startswith("#"):
            i += 1
            continue

        # Check class/struct scope entry
        m_cls = _CPP_CLASS_RE.match(stripped)
        if m_cls and not stripped.endswith(";"):
            open_idx = i
            while open_idx < min(total, i + 4) and "{" not in code_lines[open_idx]:
                open_idx += 1
            if open_idx < total and "{" in code_lines[open_idx]:
                cls_name = m_cls.group(1)
                enclosing_class.append((depth, cls_name))
                # Update depth through open_idx and continue inside class so methods are captured
                for j in range(i, open_idx + 1):
                    depth += code_lines[j].count("{") - code_lines[j].count("}")
                i = open_idx + 1
                continue

        # Check function/method/TORCH_LIBRARY_IMPL definition at top-level or class-member level
        is_candidate_hdr = False
        func_name = ""
        kind = "function"
        m_torch = _TORCH_IMPL_RE.match(stripped)
        if m_torch:
            func_name = "TORCH_LIBRARY_IMPL"
            kind = "plugin_impl"
            is_candidate_hdr = True
        else:
            if not re.match(r"^(?:if|for|while|switch|else|catch|return|typedef|using)\b", stripped):
                # Join up to 4 lines to detect multi-line signature ending in '{'
                sig_end = i
                sig_parts = [code]
                found_open = "{" in code
                while not found_open and sig_end + 1 < min(total, i + 6):
                    if ";" in code_lines[sig_end]:
                        break
                    sig_end += 1
                    sig_parts.append(code_lines[sig_end])
                    if "{" in code_lines[sig_end]:
                        found_open = True
                        break
                if found_open:
                    sig_joined = " ".join(p.strip() for p in sig_parts)
                    before_brace = sig_joined.split("{", 1)[0].strip()
                    if "(" in before_brace and ")" in before_brace and not before_brace.endswith(";"):
                        m_fn = re.search(r"([A-Za-z_]\w*(?:::[A-Za-z_]\w*)?)\s*\(", before_brace)
                        if m_fn:
                            cand_name = m_fn.group(1)
                            if cand_name not in {"if", "for", "while", "switch", "catch", "sizeof", "alignas"}:
                                is_candidate_hdr = True
                                prefix_cls = enclosing_class[-1][1] if enclosing_class else ""
                                func_name = f"{prefix_cls}::{cand_name}" if (prefix_cls and "::" not in cand_name) else cand_name
                                if "__global__" in sig_joined or "__aicore__" in sig_joined:
                                    kind = "kernel_func"

        if is_candidate_hdr:
            # Find start including any immediately preceding template/attribute line
            start = i
            if start > 0 and lines[start - 1].strip().startswith(("template", "__aicore__", "extern \"C\"")):
                start = i - 1
            open_idx = i
            while open_idx < min(total, i + 6) and "{" not in code_lines[open_idx]:
                open_idx += 1
            if open_idx < total and "{" in code_lines[open_idx]:
                local_depth = 0
                end_idx = open_idx
                while end_idx < total:
                    local_depth += code_lines[end_idx].count("{") - code_lines[end_idx].count("}")
                    if local_depth <= 0:
                        break
                    end_idx += 1
                if end_idx < total and local_depth == 0:
                    blocks.append({
                        "name": func_name,
                        "kind": kind,
                        "start_line": start + 1,
                        "end_line": end_idx + 1,
                        "lines": lines[start : end_idx + 1],
                    })
                    # Advance past block without altering outer depth
                    i = end_idx + 1
                    continue

        depth += code.count("{") - code.count("}")
        while enclosing_class and depth <= enclosing_class[-1][0]:
            enclosing_class.pop()
        i += 1

    return blocks


def _compress_cpp_block_to_skeleton(
    relpath: str,
    block: Mapping[str, Any],
    *,
    keywords: Sequence[str] = (),
    max_lines: int = 25,
    max_chars: int = 2000,
) -> str:
    """Compress a brace-balanced C++ block to <=max_lines and <=max_chars with balanced braces."""
    lines = list(block["lines"])
    start_line = int(block["start_line"])
    end_line = int(block["end_line"])
    header = f"// file: {relpath} (L{start_line}-L{end_line})"
    raw_full = "\n".join([header, *lines]).strip("\n")
    if len(lines) + 1 <= max_lines and len(raw_full) <= max_chars:
        return raw_full

    total = len(lines)
    if total <= 2:
        return raw_full

    # For macro blocks (no braces), keep head + key lines + tail
    if block.get("kind") == "tiling_macro":
        keep = {0, total - 1}
        for idx in range(1, total - 1):
            if len(keep) + 1 >= max_lines - 1:
                break
            keep.add(idx)
        selected = sorted(keep)
        out_lines = [header]
        prev = -1
        for idx in selected:
            if prev >= 0 and idx > prev + 1:
                out_lines.append(f"  // ... (omitted {idx - prev - 1} lines)")
            out_lines.append(lines[idx])
            prev = idx
        return "\n".join(out_lines[:max_lines])

    # Identify opening brace line of the block
    open_idx = 0
    while open_idx < total and "{" not in _line_code_only(lines[open_idx]):
        open_idx += 1
    if open_idx >= total:
        open_idx = 0
    close_idx = total - 1

    # Track nesting depth & matching brace pairs inside the block (depth 1 = function body)
    line_depths: list[int] = []
    open_stack: list[int] = []
    pair_open_to_close: dict[int, int] = {}
    pair_close_to_open: dict[int, int] = {}
    enclosing_pairs: list[list[tuple[int, int]]] = [[] for _ in range(total)]
    cur_depth = 0
    for idx, line in enumerate(lines):
        code = _line_code_only(line)
        line_depths.append(cur_depth)
        for ch in code:
            if ch == "{":
                cur_depth += 1
                if cur_depth >= 2:
                    open_stack.append(idx)
            elif ch == "}":
                if cur_depth >= 2 and open_stack:
                    o_idx = open_stack.pop()
                    pair_open_to_close[o_idx] = idx
                    pair_close_to_open[idx] = o_idx
                cur_depth -= 1
    # Map each line to its enclosing inner {..} blocks (depth >= 2)
    for o_idx, c_idx in pair_open_to_close.items():
        for mid in range(o_idx + 1, c_idx):
            enclosing_pairs[mid].append((o_idx, c_idx))

    # Mandatory lines: signature through opening '{' and closing '}'
    keep: set[int] = set(range(0, open_idx + 1))
    keep.add(close_idx)

    # Expand any multi-line statement starting at idx until parens balance and ';' or '{'
    def _statement_span(idx: int) -> list[int]:
        span = [idx]
        p_bal = _line_code_only(lines[idx]).count("(") - _line_code_only(lines[idx]).count(")")
        j = idx
        while p_bal > 0 and j + 1 < close_idx and len(span) < 4:
            j += 1
            span.append(j)
            c_j = _line_code_only(lines[j])
            p_bal += c_j.count("(") - c_j.count(")")
        if p_bal != 0:
            return []
        return span

    def _required_lines_for(idx: int) -> set[int]:
        span = _statement_span(idx)
        if not span:
            return set()
        req = set(span)
        # Transitive closure over enclosing pairs AND dual-brace lines like `} else {`
        queue = list(req)
        while queue:
            s = queue.pop()
            c_s = _line_code_only(lines[s])
            # Check brace matching for opening `{`, closing `}`, and dual `} else {` lines
            if "{" in c_s:
                if s in pair_open_to_close:
                    partner = pair_open_to_close[s]
                    if partner not in req:
                        req.add(partner)
                        queue.append(partner)
                elif s != open_idx and "}" not in c_s:
                    return set()
            if "}" in c_s:
                if s in pair_close_to_open:
                    partner = pair_close_to_open[s]
                    if partner not in req:
                        req.add(partner)
                        queue.append(partner)
                elif s != close_idx and "{" not in c_s:
                    return set()
            for o_idx, c_idx in enclosing_pairs[s]:
                if o_idx not in req:
                    req.add(o_idx)
                    queue.append(o_idx)
                if c_idx not in req:
                    req.add(c_idx)
                    queue.append(c_idx)
        return req

    kw_lower = [str(k).lower() for k in keywords if str(k).strip()]

    # Priority 1: up to 2 local tensor/buffer declarations at depth 1
    decl_added = 0
    for idx in range(open_idx + 1, close_idx):
        if decl_added >= 2:
            break
        if _LOCAL_DECL_RE.search(lines[idx]) and not lines[idx].strip().startswith("//"):
            req = _required_lines_for(idx)
            if req and len(keep | req) <= max_lines - 4:
                keep |= req
                decl_added += 1

    # Priority 2: score all body statements by AscendC primitive & keyword density
    scored_body: list[tuple[int, int]] = []
    for idx in range(open_idx + 1, close_idx):
        if idx in keep:
            continue
        stripped = lines[idx].strip()
        if not stripped or stripped.startswith("//") or stripped in {"{", "}"}:
            continue
        score = 0
        if _SKELETON_PRIMITIVE_RE.search(stripped):
            score += 10
        for tok in _API_STRONG_TOKENS:
            if tok in stripped:
                score += 14
        low_line = stripped.lower()
        for kw in kw_lower:
            if kw in low_line:
                score += 8
        if score > 0:
            scored_body.append((score, idx))

    scored_body.sort(key=lambda pair: (-pair[0], pair[1]))

    # Budget lines accounting for header (1) + up to 3 omission markers
    max_code_lines = max(6, max_lines - 4)
    for _, idx in scored_body:
        req = _required_lines_for(idx)
        if not req:
            continue
        candidate = keep | req
        if len(candidate) <= max_code_lines:
            keep = candidate

    # Render with omission comments, respecting max_lines and max_chars
    def _render_indices(indices: Sequence[int], *, include_omissions: bool = True) -> list[str]:
        rendered = [header]
        prev = -1
        for idx in indices:
            if include_omissions and prev >= 0 and idx > prev + 1:
                omitted = idx - prev - 1
                rendered.append(f"  // ... (omitted {omitted} lines)")
            rendered.append(lines[idx])
            prev = idx
        return rendered

    ordered = sorted(keep)
    out_lines = _render_indices(ordered, include_omissions=True)
    if len(out_lines) > max_lines:
        out_lines = _render_indices(ordered, include_omissions=False)

    # If still over max_lines or max_chars, drop lowest-priority non-mandatory lines in balanced groups
    mandatory = set(range(0, open_idx + 1)) | {close_idx}
    drop_order = [idx for _, idx in reversed(scored_body) if idx in keep and idx not in mandatory]
    while (len(out_lines) > max_lines or len("\n".join(out_lines)) > max_chars) and drop_order:
        victim = drop_order.pop(0)
        if victim not in keep or victim in mandatory:
            continue
        # Remove victim; also prune any empty inner {..} whose interior is now empty
        keep.discard(victim)
        changed = True
        while changed:
            changed = False
            for o_idx, c_idx in list(pair_open_to_close.items()):
                if o_idx in keep and c_idx in keep and o_idx not in mandatory and c_idx not in mandatory:
                    if not any(m in keep for m in range(o_idx + 1, c_idx)):
                        keep.discard(o_idx)
                        keep.discard(c_idx)
                        changed = True
        ordered = sorted(keep)
        out_lines = _render_indices(ordered, include_omissions=True)
        if len(out_lines) > max_lines:
            out_lines = _render_indices(ordered, include_omissions=False)

    result = "\n".join(out_lines)
    # Final safety verify brace balance; if unbalanced, fall back to signature + omitted + close
    b_delta, _, min_b = _brace_paren_balance(result)
    if b_delta != 0 or min_b < 0:
        safe = [header, *lines[: open_idx + 1], f"  // ... (omitted {max(0, close_idx - open_idx - 1)} lines)", lines[close_idx]]
        result = "\n".join(safe[:max_lines])
    return result


def extract_semantic_code_skeleton(
    files: Mapping[str, str],
    *,
    keywords: Sequence[str] = (),
    min_lines: int = 10,
    max_lines: int = 25,
    max_chars: int = 2000,
) -> str:
    """Deterministic fallback: extract a 10-25 line brace-balanced AscendC semantic code skeleton."""
    del min_lines
    if not files:
        return ""
    preferred_names = ("compute", "process", "copyin", "copyout", "tiling", "init", "kernel", "epilogue")
    kw_lower = [str(k).lower() for k in keywords if str(k).strip()]
    best_score = -1
    best_choice: tuple[str, dict[str, Any]] | None = None

    for name in sorted(files, key=_file_manifest_priority):
        if not name.endswith((".cpp", ".h", ".hpp")):
            continue
        text = str(files[name] or "")
        if not text.strip():
            continue
        blocks = _extract_cpp_blocks(text)
        prio_tier = _file_manifest_priority(name)[0]
        file_bonus = max(0, 24 - prio_tier * 5)
        for blk in blocks:
            body = "\n".join(blk["lines"])
            n_lines = len(blk["lines"])
            if n_lines < 3:
                continue
            score = file_bonus
            blk_name_low = str(blk.get("name") or "").lower()
            if any(p in blk_name_low for p in preferred_names):
                score += 18
            if blk.get("kind") == "kernel_func":
                score += 12
            elif blk.get("kind") == "tiling_macro":
                score += 8
            strong_hits = sum(1 for tok in _API_STRONG_TOKENS if tok in body)
            score += strong_hits * 10
            prim_hits = len(set(_SKELETON_PRIMITIVE_RE.findall(body)))
            score += min(prim_hits, 10) * 4
            body_low = body.lower()
            for kw in kw_lower:
                if kw in body_low:
                    score += 10
            # Slight preference for rich blocks (10..120 lines) over 3-line stubs
            if 8 <= n_lines <= 120:
                score += 6
            if score > best_score:
                best_score = score
                best_choice = (name, blk)

    if best_choice is not None:
        relpath, blk = best_choice
        return _compress_cpp_block_to_skeleton(
            relpath,
            blk,
            keywords=keywords,
            max_lines=max_lines,
            max_chars=max_chars,
        )

    # Fallback when no structured C++ block exists (e.g. snippet-only file)
    fallback = extract_kernel_code_snippet(
        files, keywords=keywords, min_lines=8, max_lines=max_lines, max_chars=max_chars
    )
    return _validate_untruncated_snippet(fallback, max_lines=max_lines, max_chars=max_chars)


SKELETON_VALIDATOR_MAX_LINES = 30
SKELETON_VALIDATOR_MAX_CHARS = 2800


def _has_file_header_comment(lines: Sequence[str]) -> bool:
    return bool(lines and lines[0].lstrip().lower().startswith("// file:"))


def validate_semantic_code_skeleton(
    snippet: str,
    files: Mapping[str, str] | None = None,
    *,
    source_diff: str = "",
    allow_diff: bool = False,
    max_lines: int = SKELETON_VALIDATOR_MAX_LINES,
    max_chars: int = SKELETON_VALIDATOR_MAX_CHARS,
) -> tuple[bool, str]:
    """Validate an LLM-produced or extracted code skeleton for completeness and source grounding."""
    text = str(snippet or "").strip()
    if not text:
        return False, "empty_snippet"
    if not allow_diff and _is_unified_diff(text):
        return False, "unified_diff_disallowed"
    lines = text.splitlines()
    body_line_count = len(lines) - (1 if _has_file_header_comment(lines) else 0)
    if body_line_count > max_lines:
        return False, f"too_many_lines:{body_line_count}>{max_lines}"
    if len(text) > max_chars:
        return False, f"too_many_chars:{len(text)}>{max_chars}"

    # Check mid-statement truncation on last non-empty non-comment line
    code_lines = [ln for ln in lines if ln.strip() and not ln.strip().startswith("//")]
    if not code_lines:
        return False, "comment_only"
    last_code = _strip_cpp_comments(code_lines[-1]).strip()
    if _DANGLING_END_RE.search(last_code):
        return False, "mid_statement_truncation"
    if lines[-1].strip() == "...":
        return False, "trailing_ellipsis_truncation"

    if not allow_diff and not _is_unified_diff(text):
        b_delta, p_delta, min_b = _brace_paren_balance(text)
        if b_delta != 0 or min_b < 0:
            return False, f"unbalanced_braces:delta={b_delta}"
        if p_delta != 0:
            return False, f"unbalanced_parens:delta={p_delta}"

    # Source-symbol grounding check against real .cpp/.h files or diff
    ground_parts: list[str] = []
    if files:
        ground_parts.extend(str(v or "") for v in files.values())
    if source_diff:
        ground_parts.append(str(source_diff))
    real_source = "\n".join(ground_parts)
    if real_source.strip():
        body_no_comments = _strip_cpp_comments(text)
        idents = sorted({
            tok for tok in _CPP_IDENT_RE.findall(body_no_comments)
            if tok not in _CPP_KEYWORDS
        })
        if idents:
            real_idents = set(_CPP_IDENT_RE.findall(_strip_cpp_comments(real_source)))
            matched = [tok for tok in idents if tok in real_idents]
            strong_matched = [tok for tok in _API_STRONG_TOKENS if tok in body_no_comments and tok in real_source]
            ratio = len(matched) / len(idents)
            if not strong_matched and len(matched) < min(2, len(idents)) and ratio < 0.40:
                return False, f"ungrounded_symbols:{len(matched)}/{len(idents)}"
            if len(idents) >= 4 and ratio < 0.30:
                return False, f"low_symbol_grounding:{len(matched)}/{len(idents)}"

    return True, ""


def _validate_untruncated_snippet(
    v: Any,
    *,
    max_lines: int = SKELETON_VALIDATOR_MAX_LINES,
    max_chars: int = SKELETON_VALIDATOR_MAX_CHARS,
) -> str:
    """Bound a code_snippet on complete line/block boundaries without mid-line or character slicing."""
    text = str(v or "").strip()
    if not text:
        return ""
    lines = text.splitlines()
    # Strip bare trailing "..." from any legacy snippet
    while lines and lines[-1].strip() == "...":
        lines.pop()
    if not lines:
        return ""
    cleaned = "\n".join(lines).strip()
    header_lines = 1 if _has_file_header_comment(lines) else 0
    total_line_cap = max_lines + header_lines
    if len(lines) <= total_line_cap and len(cleaned) <= max_chars:
        return cleaned

    # Bound by full lines and close any dangling open braces cleanly
    is_diff = _is_unified_diff(cleaned)
    marker = "// ... (skeleton bounded)"
    reserve_lines = 2 if is_diff else 3
    line_cap = max(3, total_line_cap - reserve_lines)
    kept: list[str] = []
    used = 0
    char_cap = max(200, max_chars - len(marker) - 32)
    for ln in lines:
        if len(kept) >= line_cap:
            break
        add = len(ln) + (1 if kept else 0)
        if used + add > char_cap:
            break
        kept.append(ln)
        used += add

    # Drop any trailing dangling line (e.g., incomplete call ending in ',' or '(')
    while len(kept) > 1:
        tail = _strip_cpp_comments(kept[-1]).strip()
        if tail and _DANGLING_END_RE.search(tail):
            kept.pop()
        else:
            break

    if not is_diff:
        b_delta, _, _ = _brace_paren_balance("\n".join(kept))
        kept.append(marker)
        if b_delta > 0:
            for depth in range(b_delta - 1, -1, -1):
                if len(kept) < total_line_cap:
                    kept.append(("  " * depth) + "}")
    else:
        kept.append(marker)
    return "\n".join(kept[:total_line_cap]).strip()


_TRIVIAL_HELPER_NAME_RE = re.compile(
    r"^(?:device)?(?:ceil_?div|align(?:up|down)?|round\d*|min|max|clamp|"
    r"to_?scalar|from_?scalar|scalar_?to_?dma|load_?tile|store_?tile|"
    r"is_?base_?format|check_?groups|name)$",
    re.IGNORECASE,
)
_CORE_COMPUTE_SYMBOL_RE = re.compile(
    r"(?:process|compute|run|quantize|activate|multiply|reduce|matmul|mmad|epilogue|softmax|norm|scan|sort|attention)",
    re.IGNORECASE,
)
_SECONDARY_CORE_SYMBOL_RE = re.compile(
    r"(?:init|tiling|kernel|configure|launch|npu|staged|pack|copy_?panel|torch_library)",
    re.IGNORECASE,
)


def _manifest_symbol_score(blk: Mapping[str, Any]) -> tuple[float, int, int]:
    """Rank extracted C++ blocks so core kernels/methods outrank short utility helpers."""
    name = str(blk.get("name") or "")
    leaf = name.rsplit("::", 1)[-1]
    kind = str(blk.get("kind") or "function")
    start_line = int(blk.get("start_line") or 0)
    end_line = int(blk.get("end_line") or start_line)
    span = max(1, end_line - start_line + 1)
    lines = blk.get("lines") or ()
    header_text = "\n".join(str(x) for x in lines[:3])
    body_text = "\n".join(str(x) for x in lines)

    is_entry = (
        "__global__" in header_text
        or 'extern "C"' in header_text
        or kind in {"tiling_macro", "plugin_impl"}
        or "TORCH_LIBRARY" in name
    )
    is_trivial_name = bool(_TRIVIAL_HELPER_NAME_RE.match(leaf))

    score = min(float(span), 100.0) * 0.6
    if span >= 10:
        score += 14.0
    elif span <= 4 and not is_entry:
        score -= 40.0

    if is_trivial_name and not is_entry:
        score -= 28.0
    if is_entry:
        score += 22.0 if ("__global__" in header_text or 'extern "C"' in header_text) else 16.0
    if kind == "kernel_func":
        score += 6.0
    if _CORE_COMPUTE_SYMBOL_RE.search(name):
        score += 18.0
    elif _SECONDARY_CORE_SYMBOL_RE.search(name):
        score += 10.0

    api_hits = sum(1 for tok in _API_STRONG_TOKENS if tok in body_text)
    prim_hits = len(set(_SKELETON_PRIMITIVE_RE.findall(body_text)))
    score += min(api_hits, 5) * 4.0 + min(prim_hits, 6) * 2.0
    return (score, span, -start_line)


def build_source_manifest_index(
    files: Mapping[str, str],
    *,
    max_files: int = 8,
    max_symbols: int = 4,
) -> list[dict[str, Any]]:
    """Build compact inline archive file & symbol manifest with core-importance symbol ranking."""
    if not files:
        return []
    ordered = sorted(files, key=_file_manifest_priority)
    manifest: list[dict[str, Any]] = []
    for name in ordered:
        low = str(name or "").lower()
        if low.endswith(("requirements.txt", ".md")) and len(ordered) > max_files:
            continue
        text = str(files[name] or "")
        line_count = len(text.splitlines())
        byte_len = len(text.encode("utf-8", errors="replace"))
        role = _file_manifest_role(name)
        symbols: list[str] = []
        if low.endswith((".cpp", ".h", ".hpp")):
            blocks = _extract_cpp_blocks(text)
            if blocks:
                scored = sorted(
                    blocks,
                    key=_manifest_symbol_score,
                    reverse=True,
                )
                # Filter trivial <=4-line helpers if any substantial blocks exist in this file
                non_trivial = [
                    b for b in scored
                    if (int(b["end_line"]) - int(b["start_line"]) + 1 > 4)
                    or str(b.get("kind") or "") in {"tiling_macro", "plugin_impl"}
                    or "TORCH_LIBRARY" in str(b.get("name") or "")
                    or "__global__" in "\n".join(b.get("lines") or ()[:3])
                ]
                pool = non_trivial or scored
                seen_names: set[str] = set()
                for blk in pool:
                    blk_name = str(blk.get("name") or "")
                    if blk_name in seen_names:
                        continue
                    seen_names.add(blk_name)
                    sym = f"{blk_name}@L{blk['start_line']}-L{blk['end_line']}"
                    symbols.append(sym)
                    if len(symbols) >= max_symbols:
                        break
        elif low.endswith(".py"):
            for idx, ln in enumerate(text.splitlines(), start=1):
                m_py = _PY_DEF_RE.match(ln)
                if m_py:
                    sym = f"{m_py.group(1)}@L{idx}"
                    if sym not in symbols:
                        symbols.append(sym)
                    if len(symbols) >= max_symbols:
                        break
        manifest.append({
            "path": str(name),
            "lines": line_count,
            "bytes": byte_len,
            "role": role,
            "symbols": symbols,
        })
        if len(manifest) >= max_files:
            break
    return manifest

