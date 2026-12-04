"""Behavior tests for the runner and the real Python adapter."""

import json
import os

import pytest
from deepseek_recipe import Tokenizer

from deepseek_stream_conformance.cli import TOKENIZER_MODEL, TOKENIZER_REVISION
from deepseek_stream_conformance.conformance import (
    Chunking,
    ToolCall,
    chunkings_for,
    normalize_chat_completions,
    parse_sse,
    run_case,
)
from deepseek_stream_conformance.corpus import (
    CONTROL_THINKING_MARKER_CASE,
    ORDINARY_THINKING_MARKER_CASE,
    PLAIN_TEXT_CASE,
    SELF_CLOSING_TOOL_CASE,
    builtin_cases,
    case_for_protocol,
)
from deepseek_stream_conformance.protocols import ResponseProtocol
from deepseek_stream_conformance.recipe_python import RecipePythonAdapter


@pytest.mark.parametrize("case", builtin_cases(), ids=lambda case: case.id)
def test_offline_cases_across_every_two_way_split(case):
    report = run_case(RecipePythonAdapter(), case)
    assert not report.failures, report.as_dict()


@pytest.mark.parametrize("protocol", ResponseProtocol)
def test_runner_detects_malformed_self_closing_tool_arguments(protocol):
    case = case_for_protocol(SELF_CLOSING_TOOL_CASE, protocol)
    report = run_case(RecipePythonAdapter(), case, (Chunking("whole"),))
    assert len(report.failures) == 1
    failure = report.failures[0]
    assert not failure.matches_expected
    assert failure.actual is not None
    assert not failure.actual.tool_calls[0].valid_json
    assert failure.actual.tool_calls[0].arguments == '{"location": '


@pytest.mark.parametrize(
    "protocol,terminal",
    [
        (ResponseProtocol.RESPONSES, "response.completed"),
        (ResponseProtocol.MESSAGES, "message_stop"),
    ],
)
def test_named_protocol_terminal_events(protocol, terminal):
    case = case_for_protocol(PLAIN_TEXT_CASE, protocol)
    stream = RecipePythonAdapter().run(case, Chunking("whole"))
    assert f"event: {terminal}\n".encode() in stream


def test_chunk_plan_covers_whole_per_unit_and_every_split():
    plan = chunkings_for(4)
    assert plan[0] == Chunking("whole")
    assert {cut for chunking in plan for cut in chunking.cuts} == {1, 2, 3}
    assert Chunking("per-unit", (1, 2, 3)) in plan
    assert all(Chunking(f"split-{cut}", (cut,)) in plan for cut in (1, 2, 3))


def test_sse_decoding_is_independent_of_transport_chunk_size():
    stream = 'data: {"text":"celsius✅"}\r\n\r\ndata: [DONE]\r\n\r\n'.encode()
    expected = ['{"text":"celsius✅"}', "[DONE]"]
    assert parse_sse(stream) == expected
    for size in range(1, len(stream) + 1):
        assert parse_sse(stream, chunk_size=size) == expected


def test_sse_decoding_rejects_truncated_event():
    with pytest.raises(ValueError, match="unterminated SSE event"):
        parse_sse(b"data: incomplete")


def test_sse_decoding_supports_cr_only_line_endings():
    stream = b'data: {"choices": []}\r\rdata: [DONE]\r\r'
    assert parse_sse(stream, chunk_size=1) == ['{"choices": []}', "[DONE]"]


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity", "1e400"])
def test_tool_arguments_reject_non_finite_json_numbers(constant):
    call = ToolCall.from_raw("f", f'{{"x": {constant}}}')
    assert not call.valid_json


def test_chat_completion_tool_name_fragments_are_accumulated():
    events = [
        json.dumps(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {"name": "get_", "arguments": ""},
                                }
                            ]
                        },
                    }
                ]
            }
        ),
        json.dumps(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {
                                        "name": "current_weather",
                                        "arguments": "{}",
                                    },
                                }
                            ]
                        },
                    }
                ]
            }
        ),
        "[DONE]",
    ]
    result = normalize_chat_completions(events)
    assert result.tool_calls[0].name == "get_current_weather"


@pytest.fixture(scope="module")
def official_tokenizer():
    tokenizer_file = os.environ.get("DEEPSEEK_STREAM_CONFORMANCE_TOKENIZER_FILE")
    if tokenizer_file:
        return Tokenizer.from_file(tokenizer_file)
    return Tokenizer.from_pretrained(TOKENIZER_MODEL, revision=TOKENIZER_REVISION)


@pytest.mark.skipif(
    os.environ.get("DEEPSEEK_STREAM_CONFORMANCE_ONLINE") != "1"
    and not os.environ.get("DEEPSEEK_STREAM_CONFORMANCE_TOKENIZER_FILE"),
    reason="enable online tests or provide the official tokenizer.json path",
)
@pytest.mark.parametrize(
    "case",
    [
        case_for_protocol(case, protocol)
        for protocol in ResponseProtocol
        for case in (ORDINARY_THINKING_MARKER_CASE, CONTROL_THINKING_MARKER_CASE)
    ],
    ids=lambda case: case.id,
)
def test_token_identity_cases(case, official_tokenizer):
    report = run_case(RecipePythonAdapter(official_tokenizer), case)
    assert not report.failures, report.as_dict()
