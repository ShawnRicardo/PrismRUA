"""Verify which generated tokens belong to each failed native tool call."""

import json
import re
from functools import cache

_TOOL_TAG = re.compile(r"</?tool_call>")
_TOOL_MARKUP = re.compile(r"</?tool_call\b|<function=")
_CODE_PARAMETER = re.compile(r"<parameter=code>(.*?)</parameter>", re.S)
_NEWLINE = re.compile(r"\r\n|\n|\r")


def decode_reply(tokenizer, ids):
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def has_tool_markup(text):
    return bool(_TOOL_MARKUP.search(text))


def _signature(call):
    try:
        arguments = json.loads(call.arguments)
    except ValueError:
        arguments = call.arguments
    return call.name, arguments


def _tool_blocks(text, calls, parse):
    tags = list(_TOOL_TAG.finditer(text))
    if len(tags) != 2 * len(calls):
        return None
    blocks = []
    for call, opening, closing in zip(calls, tags[::2], tags[1::2], strict=True):
        if opening.group() != "<tool_call>" or closing.group() != "</tool_call>":
            return None
        start, end = opening.start(), closing.end()
        try:
            _, parsed = parse(text[start:end])
        except ValueError:
            return None
        # Order distinguishes identical calls. Re-parsing each block guards against skipped
        # or malformed blocks causing the execution index to point at another call.
        if len(parsed) != 1 or _signature(parsed[0]) != _signature(call):
            return None
        blocks.append((start, end))
    return blocks


def _code_line_offset(block, call, line):
    if line is None or line <= 1 or call.name != "python":
        return None
    code = json.loads(call.arguments).get("code")
    if not isinstance(code, str) or not code:
        return None
    line_breaks = list(_NEWLINE.finditer(code))
    if line > len(line_breaks) + 1:
        return None
    offset = line_breaks[line - 2].end()
    fields = list(_CODE_PARAMETER.finditer(block))
    if len(fields) == 1:
        field = fields[0]
        payload = field[1]
        padding = len(payload) - len(payload.lstrip("\r\n"))
        for leading in (0, padding):
            if payload.startswith(code, leading) and not payload[leading + len(code):].strip():
                return field.start(1) + leading + offset

    # Keep the escaped-JSON spelling when the native parser accepts that tool block.
    candidates = set()
    for ascii_only in (False, True):
        encoded = json.dumps(code, ensure_ascii=ascii_only)
        escaped_prefix = json.dumps(code[:offset], ensure_ascii=ascii_only)[1:-1]
        for match in re.finditer(r'"code"\s*:\s*', block):
            if block.startswith(encoded, match.end()):
                candidates.add(match.end() + 1 + len(escaped_prefix))
    return next(iter(candidates)) if len(candidates) == 1 else None


def failed_tool_spans(tokenizer, ids, calls, failures, parse):
    """Return verified half-open token intervals and the number of unlocalized errors.

    Failures are (execution index, cell-local line with a verified prefix, or None).
    Offsets refer to the actual generated IDs. Tokens crossing a tool boundary are
    omitted so they cannot assign blame outside the failed tool.
    """
    text = decode_reply(tokenizer, ids)
    blocks = _tool_blocks(text, calls, parse)
    if blocks is None or "\ufffd" in text:
        return [], len(failures)

    @cache
    def prefix(count):
        return decode_reply(tokenizer, ids[:count]).rstrip("\ufffd") if count else ""

    def boundary(offset):
        """Find the first token boundary at or after the character offset."""
        lo, hi = 0, len(ids)
        while lo < hi:
            mid = (lo + hi) // 2
            if len(prefix(mid)) < offset:
                lo = mid + 1
            else:
                hi = mid
        left, right = prefix(max(0, lo - 1)), prefix(lo)
        if not (text.startswith(left) and text.startswith(right) and len(right) >= offset):
            return None
        if lo > 0 and len(left) >= offset:
            return None
        return lo, len(right) == offset

    spans = []
    for index, line in failures:
        char_start, char_end = blocks[index]
        start_boundary, end_boundary = boundary(char_start), boundary(char_end)
        if start_boundary is None or end_boundary is None:
            continue
        start = start_boundary[0]
        end = end_boundary[0] if end_boundary[1] else end_boundary[0] - 1
        line_offset = _code_line_offset(text[char_start:char_end], calls[index], line)
        if line_offset is not None:
            located = boundary(char_start + line_offset)
            if located is not None:
                first_on_line = located[0] if located[1] else located[0] - 1
                start = max(start, first_on_line)
        if start < end:
            spans.append((start, end))
    if any(a_end > b_start for (_, a_end), (b_start, _) in zip(spans, spans[1:])):
        return [], len(failures)
    return spans, len(failures) - len(spans)
