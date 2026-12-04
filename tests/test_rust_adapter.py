"""Optional integration tests for a locally built Rust adapter binary."""

import os

import pytest

from deepseek_stream_conformance.conformance import Chunking, run_case
from deepseek_stream_conformance.corpus import (
    CONTROL_THINKING_MARKER_CASE,
    ORDINARY_THINKING_MARKER_CASE,
    SELF_CLOSING_TOOL_CASE,
    builtin_cases,
    case_for_protocol,
)
from deepseek_stream_conformance.protocols import ResponseProtocol
from deepseek_stream_conformance.rust_adapter import RecipeRustAdapter

RUST_BIN = os.environ.get("DEEPSEEK_STREAM_CONFORMANCE_RUST_BIN")
TOKENIZER_FILE = os.environ.get("DEEPSEEK_STREAM_CONFORMANCE_TOKENIZER_FILE")
pytestmark = pytest.mark.skipif(not RUST_BIN, reason="set the Rust adapter binary path")


@pytest.mark.parametrize("case", builtin_cases(), ids=lambda case: case.id)
def test_rust_offline_cases(case):
    per_unit = Chunking("per-unit", tuple(range(1, case.source_length)))
    report = run_case(RecipeRustAdapter(RUST_BIN), case, (per_unit,))
    assert not report.failures, report.as_dict()


@pytest.mark.parametrize("protocol", ResponseProtocol)
def test_rust_main_detects_malformed_self_closing_tool_arguments(protocol):
    case = case_for_protocol(SELF_CLOSING_TOOL_CASE, protocol)
    report = run_case(RecipeRustAdapter(RUST_BIN), case, (Chunking("whole"),))
    assert len(report.failures) == 1
    failure = report.failures[0]
    assert failure.actual is not None
    assert not failure.actual.tool_calls[0].valid_json


@pytest.mark.skipif(not TOKENIZER_FILE, reason="set the official tokenizer.json path")
@pytest.mark.parametrize(
    "case",
    [
        case_for_protocol(case, protocol)
        for protocol in ResponseProtocol
        for case in (ORDINARY_THINKING_MARKER_CASE, CONTROL_THINKING_MARKER_CASE)
    ],
    ids=lambda case: case.id,
)
def test_rust_token_identity_cases(case):
    adapter = RecipeRustAdapter(RUST_BIN, tokenizer_path=TOKENIZER_FILE)
    report = run_case(adapter, case)
    assert not report.failures, report.as_dict()
