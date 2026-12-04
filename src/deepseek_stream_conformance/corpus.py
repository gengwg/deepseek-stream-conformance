"""Built-in transcripts with explicit semantic expectations."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .conformance import (
    Case,
    SemanticResult,
    TextTranscript,
    TokenTranscript,
    ToolCall,
)
from .protocols import ResponseProtocol

WEATHER_SCHEMA = {
    "type": "object",
    "properties": {
        "location": {"type": "string"},
        "unit": {"type": "string"},
    },
}

TOOL_TRANSCRIPT = """<｜DSML｜tool_calls>
<｜DSML｜invoke name="get_current_weather">
<｜DSML｜parameter name="location" string="true">Tokyo</｜DSML｜parameter>
<｜DSML｜parameter name="unit" string="true">celsius✅</｜DSML｜parameter>
</｜DSML｜invoke>
</｜DSML｜tool_calls>"""

SELF_CLOSING_TOOL_TRANSCRIPT = """<｜DSML｜tool_calls>
<｜DSML｜invoke name="get_current_weather">
<｜DSML｜parameter name="location" string="true"/>
<｜DSML｜parameter name="unit" string="false"/>
</｜DSML｜invoke>
</｜DSML｜tool_calls>"""


def _request(
    protocol: ResponseProtocol, *, thinking: bool = False, tools: bool = False
) -> dict[str, Any]:
    if protocol == ResponseProtocol.RESPONSES:
        request: dict[str, Any] = {
            "model": "DeepSeek-V4.1-Flash",
            "input": "hi",
            "stream": True,
        }
        if not thinking:
            request["reasoning"] = {"effort": "none"}
        if tools:
            request["tools"] = [
                {
                    "type": "function",
                    "name": "get_current_weather",
                    "parameters": WEATHER_SCHEMA,
                }
            ]
        return request

    request = {
        "model": "DeepSeek-V4.1-Flash",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
    }
    if not thinking:
        request["thinking"] = {"type": "disabled"}
    if tools and protocol == ResponseProtocol.CHAT_COMPLETIONS:
        request["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": "get_current_weather",
                    "parameters": WEATHER_SCHEMA,
                },
            }
        ]
    elif tools:
        request["tools"] = [
            {"name": "get_current_weather", "input_schema": WEATHER_SCHEMA}
        ]
    return request


def _tool_call(arguments: str) -> ToolCall:
    return ToolCall.from_raw("get_current_weather", arguments)


PLAIN_TEXT_CASE = Case(
    name="plain-text",
    request=_request(ResponseProtocol.CHAT_COMPLETIONS),
    transcript=TextTranscript("Hello, world!"),
    expected=SemanticResult(content="Hello, world!", finish_reason="stop"),
)

TOOL_CALL_CASE = Case(
    name="unicode-tool-call",
    request=_request(ResponseProtocol.CHAT_COMPLETIONS, tools=True),
    transcript=TextTranscript(TOOL_TRANSCRIPT),
    expected=SemanticResult(
        tool_calls=(_tool_call('{"location": "Tokyo", "unit": "celsius✅"}'),),
        finish_reason="tool_calls",
    ),
)

SELF_CLOSING_TOOL_CASE = Case(
    name="self-closing-tool-parameters",
    request=_request(ResponseProtocol.CHAT_COMPLETIONS, tools=True),
    transcript=TextTranscript(SELF_CLOSING_TOOL_TRANSCRIPT),
    expected=SemanticResult(
        tool_calls=(_tool_call('{"location": "", "unit": null}'),),
        finish_reason="tool_calls",
    ),
)

IMPLICIT_EOS_CASE = Case(
    name="implicit-end-of-stream",
    request=_request(ResponseProtocol.CHAT_COMPLETIONS),
    transcript=TextTranscript("partial response"),
    expected=SemanticResult(content="partial response", finish_reason="stop"),
    explicit_finish=False,
)

# Token IDs verified against the DeepSeek-V4.1-Flash-1017 tokenizer. The
# ordinary spelling comes from deepseek-recipe issue #45; ID 128822 is </think>.
ORDINARY_THINKING_MARKER_CASE = Case(
    name="ordinary-token-thinking-marker",
    request=_request(ResponseProtocol.CHAT_COMPLETIONS, thinking=True),
    transcript=TokenTranscript((4100, 20728, 28, 223, 1718, 37947, 32, 7926)),
    expected=SemanticResult(
        reasoning_content="Quoting: </think> remains", finish_reason="stop"
    ),
)

CONTROL_THINKING_MARKER_CASE = Case(
    name="control-token-thinking-marker",
    request=_request(ResponseProtocol.CHAT_COMPLETIONS, thinking=True),
    transcript=TokenTranscript((4100, 20728, 28, 223, 128822, 7926)),
    expected=SemanticResult(
        content=" remains", reasoning_content="Quoting: ", finish_reason="stop"
    ),
)


def case_for_protocol(case: Case, protocol: ResponseProtocol) -> Case:
    """Project a built-in Chat Completions case onto another response protocol."""
    if case.protocol != ResponseProtocol.CHAT_COMPLETIONS:
        raise ValueError("protocol projection requires a Chat Completions base case")
    thinking = case.request.get("thinking", {}).get("type") != "disabled"
    tools = bool(case.request.get("tools"))
    return replace(
        case,
        protocol=protocol,
        request=_request(protocol, thinking=thinking, tools=tools),
    )


def builtin_cases(
    *,
    include_tokens: bool = False,
    protocols: tuple[ResponseProtocol, ...] | None = None,
) -> tuple[Case, ...]:
    """Return the corpus for every selected protocol, including optional tokens."""
    base_cases = (PLAIN_TEXT_CASE, TOOL_CALL_CASE, IMPLICIT_EOS_CASE)
    if include_tokens:
        base_cases += (ORDINARY_THINKING_MARKER_CASE, CONTROL_THINKING_MARKER_CASE)
    selected = tuple(ResponseProtocol) if protocols is None else protocols
    return tuple(
        case_for_protocol(case, protocol)
        for protocol in selected
        for case in base_cases
    )
