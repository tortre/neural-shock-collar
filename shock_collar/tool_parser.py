"""Dual JSON + Qwen3.5 XML parser for Guava-4B assistant responses."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_FUNCTION_RE = re.compile(r"<function=([\w\-]+)>(.*?)</function>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([\w\-]+)>\s*\n?(.*?)\n?\s*</parameter>", re.DOTALL)
_FINISHED_RE = re.compile(r"\bTask\s+(complete|failed)\.?", re.IGNORECASE)


@dataclass
class ParsedResponse:
    thinking: str | None
    tool_call: dict[str, Any] | None
    finished: bool
    raw_text: str
    valid_tool_syntax: bool
    parse_error: str | None = None


def _coerce(value: str) -> Any:
    try:
        return json.loads(value)
    except (json.JSONDecodeError, ValueError):
        return value


def parse_response(response: str) -> ParsedResponse:
    # Chat template prefills `<think>\n`, so generated text may omit the opening tag.
    normalized = response
    if "</think>" in normalized and "<think>" not in normalized:
        normalized = "<think>\n" + normalized

    think_match = _THINK_RE.search(normalized)
    thinking = think_match.group(1).strip() if think_match else None

    tool_call = None
    valid_tool_syntax = True
    parse_error = None

    tc_match = _TOOL_CALL_RE.search(normalized)
    if tc_match:
        tc_inner = tc_match.group(1).strip()
        if tc_inner.startswith("{"):
            try:
                obj = json.loads(tc_inner)
                name = str(obj.get("name") or "").strip()
                args = obj.get("arguments")
                if not name or not isinstance(args, dict):
                    valid_tool_syntax = False
                    parse_error = f"Malformed JSON tool_call fields: {tc_inner!r}"
                else:
                    tool_call = {"name": name, "arguments": args}
            except json.JSONDecodeError as exc:
                valid_tool_syntax = False
                parse_error = f"JSON parse error in <tool_call>: {exc}"
        else:
            fn_match = _FUNCTION_RE.search(tc_inner)
            if not fn_match:
                valid_tool_syntax = False
                parse_error = f"Unrecognized <tool_call> format: {tc_inner!r}"
            else:
                name = fn_match.group(1).strip()
                params_block = fn_match.group(2)
                arguments = {
                    m.group(1): _coerce(m.group(2).strip())
                    for m in _PARAM_RE.finditer(params_block)
                }
                tool_call = {"name": name, "arguments": arguments}
    elif "<tool_call>" in normalized:
        valid_tool_syntax = False
        parse_error = "Unclosed <tool_call> tag"

    finished = bool(_FINISHED_RE.search(normalized))
    text_only = _TOOL_CALL_RE.sub("", _THINK_RE.sub("", normalized)).strip()

    return ParsedResponse(
        thinking=thinking,
        tool_call=tool_call,
        finished=finished,
        raw_text=text_only,
        valid_tool_syntax=valid_tool_syntax,
        parse_error=parse_error,
    )
