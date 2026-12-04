"""Conformance models, SSE decoding, normalization, and execution."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol

from .protocols import ResponseProtocol


@dataclass(frozen=True)
class TextTranscript:
    """Model output supplied as text without token identity."""

    text: str


@dataclass(frozen=True)
class TokenTranscript:
    """Model output supplied as token IDs."""

    token_ids: tuple[int, ...]


Transcript = TextTranscript | TokenTranscript


@dataclass(frozen=True)
class ToolCall:
    """A tool call with canonical JSON arguments when parsing succeeds."""

    name: str
    arguments: str
    valid_json: bool

    @classmethod
    def from_raw(cls, name: str, arguments: str) -> ToolCall:
        """Normalize valid JSON while preserving malformed arguments for diagnosis."""

        def reject_constant(value: str) -> None:
            raise ValueError(f"invalid JSON constant: {value}")

        try:
            value = json.loads(arguments, parse_constant=reject_constant)
            canonical = json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        except ValueError:
            return cls(name=name, arguments=arguments, valid_json=False)
        return cls(name=name, arguments=canonical, valid_json=True)

    def as_dict(self) -> dict[str, Any]:
        """Return the JSON report representation."""
        return {
            "name": self.name,
            "arguments": self.arguments,
            "valid_json": self.valid_json,
        }


@dataclass(frozen=True)
class SemanticResult:
    """The observable answer after transport metadata and chunking are removed."""

    content: str = ""
    reasoning_content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    finish_reason: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return the JSON report representation."""
        return {
            "content": self.content,
            "reasoning_content": self.reasoning_content,
            "tool_calls": [call.as_dict() for call in self.tool_calls],
            "finish_reason": self.finish_reason,
        }


@dataclass(frozen=True)
class Case:
    """One model transcript and the semantic result it must produce."""

    name: str
    request: dict[str, Any]
    transcript: Transcript
    expected: SemanticResult
    protocol: ResponseProtocol = ResponseProtocol.CHAT_COMPLETIONS
    explicit_finish: bool = True

    @property
    def id(self) -> str:
        """Identify both the protocol and corpus case."""
        return f"{self.protocol.value}/{self.name}"

    @property
    def source_length(self) -> int:
        """Return the number of independently chunkable source units."""
        if isinstance(self.transcript, TextTranscript):
            return len(self.transcript.text)
        return len(self.transcript.token_ids)


@dataclass(frozen=True)
class Chunking:
    """Cuts between characters for text or between token IDs for token input."""

    name: str
    cuts: tuple[int, ...] = ()


class Adapter(Protocol):
    """An implementation that turns a chunked case into a protocol SSE stream."""

    @property
    def name(self) -> str:
        """Identify the implementation and version in reports."""
        ...

    def run(self, case: Case, chunking: Chunking) -> bytes:
        """Execute one case without calling a model."""
        ...


@dataclass(frozen=True)
class RunResult:
    """One execution compared with both the expected result and whole-chunk baseline."""

    chunking: str
    actual: SemanticResult | None
    matches_expected: bool
    matches_baseline: bool
    error: str | None = None

    @property
    def passed(self) -> bool:
        """Whether execution, expectation, and baseline checks all succeeded."""
        return self.error is None and self.matches_expected and self.matches_baseline

    def as_dict(self) -> dict[str, Any]:
        """Return the JSON report representation."""
        return {
            "chunking": self.chunking,
            "actual": self.actual.as_dict() if self.actual is not None else None,
            "matches_expected": self.matches_expected,
            "matches_baseline": self.matches_baseline,
            "error": self.error,
        }


@dataclass(frozen=True)
class CaseReport:
    """All executions of one case."""

    name: str
    runs: tuple[RunResult, ...]

    @property
    def failures(self) -> tuple[RunResult, ...]:
        """Return executions that failed either comparison or raised an error."""
        return tuple(run for run in self.runs if not run.passed)

    def as_dict(self) -> dict[str, Any]:
        """Return a compact report containing full details only for failures."""
        return {
            "name": self.name,
            "runs": len(self.runs),
            "failures": [run.as_dict() for run in self.failures],
        }


def chunkings_for(length: int) -> tuple[Chunking, ...]:
    """Return whole, per-unit, and every two-way split without duplicate cuts."""
    candidates = [Chunking("whole"), Chunking("per-unit", tuple(range(1, length)))]
    candidates.extend(Chunking(f"split-{cut}", (cut,)) for cut in range(1, length))
    unique: dict[tuple[int, ...], Chunking] = {}
    for chunking in candidates:
        unique.setdefault(chunking.cuts, chunking)
    return tuple(unique.values())


def parse_sse(stream: bytes, chunk_size: int | None = None) -> list[str]:
    """Decode SSE data fields, rejecting a truncated final event.

    A chunk size of one exercises UTF-8 characters and delimiters split across
    transport reads. Event names and non-data fields are ignored because the
    payload carries the event type used by the supported protocols.
    """
    if chunk_size is not None and chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    size = (len(stream) or 1) if chunk_size is None else chunk_size
    chunks = (stream[offset : offset + size] for offset in range(0, len(stream), size))
    buffer = b""
    data_lines: list[bytes] = []
    events: list[str] = []

    def process_line(line: bytes) -> None:
        if not line:
            if data_lines:
                events.append(b"\n".join(data_lines).decode("utf-8"))
                data_lines.clear()
        elif line.startswith(b"data:"):
            data = line[5:]
            data_lines.append(data[1:] if data.startswith(b" ") else data)

    for chunk in chunks:
        buffer += chunk
        while True:
            endings = [
                position
                for position in (buffer.find(b"\n"), buffer.find(b"\r"))
                if position >= 0
            ]
            if not endings:
                break
            end = min(endings)
            if buffer[end] == 13 and end + 1 == len(buffer):
                break
            line = buffer[:end]
            delimiter_length = 2 if buffer[end : end + 2] == b"\r\n" else 1
            buffer = buffer[end + delimiter_length :]
            process_line(line)
    if buffer.endswith(b"\r"):
        process_line(buffer[:-1])
        buffer = b""
    if buffer or data_lines:
        raise ValueError("unterminated SSE event")
    return events


def normalize_chat_completions(events: list[str]) -> SemanticResult:
    """Accumulate Chat Completions SSE data into comparable semantic output."""
    content: list[str] = []
    reasoning: list[str] = []
    calls: dict[int, dict[str, str]] = {}
    finish_reason: str | None = None
    done = False
    for event in events:
        if event == "[DONE]":
            if done:
                raise ValueError("duplicate [DONE] event")
            done = True
            continue
        if done:
            raise ValueError("event after [DONE]")
        payload = json.loads(event)
        for choice in payload.get("choices", []):
            delta = choice.get("delta", {})
            content.append(delta.get("content") or "")
            reasoning.append(delta.get("reasoning_content") or "")
            for update in delta.get("tool_calls") or []:
                call = calls.setdefault(update["index"], {"name": "", "arguments": ""})
                function = update.get("function") or {}
                call["name"] += function.get("name", "")
                call["arguments"] += function.get("arguments", "")
            if choice.get("finish_reason") is not None:
                finish_reason = choice["finish_reason"]
    if not done:
        raise ValueError("missing [DONE] event")
    return SemanticResult(
        content="".join(content),
        reasoning_content="".join(reasoning),
        tool_calls=tuple(
            ToolCall.from_raw(call["name"], call["arguments"])
            for _, call in sorted(calls.items())
        ),
        finish_reason=finish_reason,
    )


def normalize_responses(events: list[str]) -> SemanticResult:
    """Accumulate OpenAI Responses events into the shared semantic output."""
    content: list[str] = []
    reasoning: list[str] = []
    calls: dict[int, dict[str, str]] = {}
    finish_reason: str | None = None
    done = False
    for event in events:
        if done:
            raise ValueError("event after Responses terminal event")
        payload = json.loads(event)
        event_type = payload["type"]
        if event_type == "response.output_text.delta":
            content.append(payload["delta"])
        elif event_type == "response.reasoning_text.delta":
            reasoning.append(payload["delta"])
        elif event_type == "response.output_item.added":
            item = payload["item"]
            if item["type"] == "function_call":
                calls[payload["output_index"]] = {
                    "name": item["name"],
                    "arguments": item["arguments"],
                }
        elif event_type == "response.function_call_arguments.delta":
            calls[payload["output_index"]]["arguments"] += payload["delta"]
        elif event_type in {"response.completed", "response.incomplete"}:
            response = payload["response"]
            incomplete = response.get("incomplete_details")
            if incomplete is None:
                finish_reason = "tool_calls" if calls else "stop"
            else:
                reason = incomplete["reason"]
                finish_reason = {
                    "max_output_tokens": "length",
                    "content_filter": "content_filter",
                }.get(reason, reason)
            done = True
        elif event_type == "response.failed":
            raise ValueError("Responses stream failed")
    if not done:
        raise ValueError("missing Responses terminal event")
    return SemanticResult(
        content="".join(content),
        reasoning_content="".join(reasoning),
        tool_calls=tuple(
            ToolCall.from_raw(call["name"], call["arguments"])
            for _, call in sorted(calls.items())
        ),
        finish_reason=finish_reason,
    )


def normalize_messages(events: list[str]) -> SemanticResult:
    """Accumulate Anthropic Messages events into the shared semantic output."""
    content: list[str] = []
    reasoning: list[str] = []
    calls: dict[int, dict[str, str]] = {}
    finish_reason: str | None = None
    done = False
    for event in events:
        if done:
            raise ValueError("event after message_stop")
        payload = json.loads(event)
        event_type = payload["type"]
        if event_type == "content_block_start":
            block = payload["content_block"]
            if block["type"] == "tool_use":
                calls[payload["index"]] = {"name": block["name"], "arguments": ""}
        elif event_type == "content_block_delta":
            delta = payload["delta"]
            delta_type = delta["type"]
            if delta_type == "text_delta":
                content.append(delta["text"])
            elif delta_type == "thinking_delta":
                reasoning.append(delta["thinking"])
            elif delta_type == "input_json_delta":
                calls[payload["index"]]["arguments"] += delta["partial_json"]
        elif event_type == "message_delta":
            stop_reason = payload["delta"].get("stop_reason")
            if stop_reason is not None:
                finish_reason = {
                    "end_turn": "stop",
                    "stop_sequence": "stop",
                    "tool_use": "tool_calls",
                    "max_tokens": "length",
                    "refusal": "content_filter",
                }.get(stop_reason, stop_reason)
        elif event_type == "message_stop":
            done = True
    if not done:
        raise ValueError("missing message_stop event")
    return SemanticResult(
        content="".join(content),
        reasoning_content="".join(reasoning),
        tool_calls=tuple(
            ToolCall.from_raw(call["name"], call["arguments"])
            for _, call in sorted(calls.items())
        ),
        finish_reason=finish_reason,
    )


def normalize_events(protocol: ResponseProtocol, events: list[str]) -> SemanticResult:
    """Normalize any supported protocol without changing the case expectation."""
    if protocol == ResponseProtocol.CHAT_COMPLETIONS:
        return normalize_chat_completions(events)
    if protocol == ResponseProtocol.RESPONSES:
        return normalize_responses(events)
    if protocol == ResponseProtocol.MESSAGES:
        return normalize_messages(events)
    raise ValueError(f"unsupported response protocol: {protocol}")


def _execute(adapter: Adapter, case: Case, chunking: Chunking) -> SemanticResult:
    stream = adapter.run(case, chunking)
    events = parse_sse(stream)
    byte_events = parse_sse(stream, chunk_size=1)
    if events != byte_events:
        raise ValueError("SSE byte chunking changed decoded events")
    return normalize_events(case.protocol, events)


def _result(
    adapter: Adapter,
    case: Case,
    chunking: Chunking,
    baseline: SemanticResult | None,
    *,
    is_baseline: bool = False,
) -> RunResult:
    try:
        actual = _execute(adapter, case, chunking)
    except Exception as error:  # noqa: BLE001 - isolate adapter failures per run
        return RunResult(
            chunking=chunking.name,
            actual=None,
            matches_expected=False,
            matches_baseline=is_baseline,
            error=f"{type(error).__name__}: {error}",
        )
    return RunResult(
        chunking=chunking.name,
        actual=actual,
        matches_expected=actual == case.expected,
        matches_baseline=is_baseline or actual == baseline,
    )


def run_case(
    adapter: Adapter, case: Case, chunkings: tuple[Chunking, ...] | None = None
) -> CaseReport:
    """Run a whole-chunk baseline followed by each selected chunking."""
    selected = chunkings if chunkings is not None else chunkings_for(case.source_length)
    remaining = [chunking for chunking in selected if chunking.cuts]
    whole = Chunking("whole")
    baseline_run = _result(adapter, case, whole, None, is_baseline=True)
    runs = [baseline_run]
    runs.extend(
        _result(adapter, case, chunking, baseline_run.actual) for chunking in remaining
    )
    return CaseReport(name=case.id, runs=tuple(runs))
