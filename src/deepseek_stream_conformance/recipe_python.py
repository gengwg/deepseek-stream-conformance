"""The real deepseek-recipe Python binding as a conformance adapter."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from importlib.metadata import version
from itertools import pairwise
from typing import TypeVar

from deepseek_recipe import (
    ConversionOptions,
    InferenceChunk,
    InferenceFinishReason,
    StreamProcessor,
    Tokenizer,
)

from .conformance import Case, Chunking, TextTranscript, TokenTranscript
from .protocols import PROTOCOL_SPECS

T = TypeVar("T", str, Sequence[int])


def _parts(source: T, cuts: tuple[int, ...]) -> list[T]:
    length = len(source)
    if (
        any(cut <= 0 or cut >= length for cut in cuts)
        or tuple(sorted(set(cuts))) != cuts
    ):
        raise ValueError(f"invalid cuts {cuts} for source length {length}")
    boundaries = (0, *cuts, length)
    return [source[start:end] for start, end in pairwise(boundaries)]


class RecipePythonAdapter:
    """Run cases through deepseek-recipe and encode Chat Completions SSE."""

    def __init__(self, tokenizer: Tokenizer | None = None) -> None:
        self._tokenizer = tokenizer

    @property
    def name(self) -> str:
        """Identify the binding and package version used for the run."""
        return f"deepseek-recipe-python/{version('deepseek-recipe')}"

    def run(self, case: Case, chunking: Chunking) -> bytes:
        """Execute mocked inference without network access or model weights."""
        spec = PROTOCOL_SPECS[case.protocol]
        request = spec.request_type(deepcopy(case.request))
        converted = request.convert(ConversionOptions())
        generator = spec.request_type.chunk_generator(converted, case.id, "conformance")
        processor = StreamProcessor(
            generator, converted.parsing_options, self._tokenizer
        )
        inference = [InferenceChunk.ready()]
        if isinstance(case.transcript, TextTranscript):
            inference.extend(
                InferenceChunk.text(part, token_count=1)
                for part in _parts(case.transcript.text, chunking.cuts)
            )
        elif isinstance(case.transcript, TokenTranscript):
            if self._tokenizer is None:
                processor.close()
                raise ValueError("token cases require the official tokenizer")
            inference.extend(
                InferenceChunk.tokens(part)
                for part in _parts(case.transcript.token_ids, chunking.cuts)
            )
        else:
            processor.close()
            raise TypeError(f"unsupported transcript: {type(case.transcript).__name__}")
        if case.explicit_finish:
            inference.append(InferenceChunk.finish(InferenceFinishReason.Stop))
        try:
            output = []
            for chunk in inference:
                output.extend(processor.push(chunk))
            output.extend(processor.finish())
            frames = []
            for chunk in output:
                event_name = spec.response_type.sse_event_name(chunk)
                prefix = f"event: {event_name}\n" if event_name is not None else ""
                frames.append(f"{prefix}data: {chunk.to_json()}\n\n")
            done = spec.response_type.sse_done_data()
            if done is not None:
                frames.append(f"data: {done}\n\n")
            return "".join(frames).encode("utf-8")
        finally:
            processor.close()
