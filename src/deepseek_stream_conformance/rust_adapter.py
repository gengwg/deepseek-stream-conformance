"""Subprocess adapter for the independent Rust protocol implementation."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from .conformance import Case, Chunking, TextTranscript

TIMEOUT_SECONDS = 10
STDERR_LIMIT = 2_000


class RecipeRustAdapter:
    """Execute one case per process through the Rust adapter binary."""

    def __init__(
        self,
        binary: str | Path,
        *,
        tokenizer_path: str | Path | None = None,
        implementation_name: str = "deepseek-recipe-rust/0.2.0",
    ) -> None:
        self._binary = Path(binary)
        if not self._binary.is_file():
            raise ValueError(f"Rust adapter binary not found: {self._binary}")
        self._tokenizer_path = (
            str(tokenizer_path) if tokenizer_path is not None else None
        )
        self._name = implementation_name

    @property
    def name(self) -> str:
        """Identify the Rust implementation used for the run."""
        return self._name

    def run(self, case: Case, chunking: Chunking) -> bytes:
        """Send a JSON job to the Rust binary and return its SSE bytes."""
        if isinstance(case.transcript, TextTranscript):
            transcript = {"kind": "text", "value": case.transcript.text}
        else:
            transcript = {"kind": "tokens", "value": case.transcript.token_ids}
        job = {
            "id": case.id,
            "protocol": case.protocol.value,
            "request": case.request,
            "transcript": transcript,
            "cuts": chunking.cuts,
            "explicit_finish": case.explicit_finish,
            "tokenizer_path": self._tokenizer_path,
        }
        result = subprocess.run(
            [self._binary],
            input=json.dumps(job).encode("utf-8"),
            capture_output=True,
            check=False,
            timeout=TIMEOUT_SECONDS,
        )
        if result.returncode:
            detail = result.stderr.decode("utf-8", errors="replace")[:STDERR_LIMIT]
            raise RuntimeError(f"Rust adapter exited {result.returncode}: {detail}")
        return result.stdout
