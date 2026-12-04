"""Command-line entry point for the built-in conformance corpus."""

from __future__ import annotations

import argparse
import json

from deepseek_recipe import Tokenizer

from .conformance import Adapter, Case, CaseReport, run_case
from .corpus import builtin_cases
from .http_adapter import LoopbackRecipeServer
from .recipe_python import RecipePythonAdapter
from .rust_adapter import RecipeRustAdapter

TOKENIZER_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
TOKENIZER_REVISION = "08c8657f02291e11b6f6b63e0e16014f8e748518"


def _run(adapter: Adapter, cases: tuple[Case, ...]) -> list[CaseReport]:
    return [run_case(adapter, case) for case in cases]


def main() -> None:
    """Run the corpus, print a JSON report, and fail on any nonconforming run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--token-tests",
        action="store_true",
        help="include token-ID cases; downloads and caches the pinned official tokenizer",
    )
    parser.add_argument(
        "--http",
        action="store_true",
        help="execute through a disposable loopback HTTP server instead of direct calls",
    )
    parser.add_argument(
        "--rust-bin",
        help="execute through this Rust adapter binary instead of the Python binding",
    )
    parser.add_argument(
        "--tokenizer-file",
        help="load a local tokenizer.json instead of downloading the pinned tokenizer",
    )
    args = parser.parse_args()
    if args.rust_bin and args.http:
        parser.error("--rust-bin cannot be combined with --http")
    if args.tokenizer_file and not args.token_tests:
        parser.error("--tokenizer-file requires --token-tests")
    if args.rust_bin and args.token_tests and not args.tokenizer_file:
        parser.error("--rust-bin with --token-tests requires --tokenizer-file")
    tokenizer = None
    if args.token_tests and not args.rust_bin:
        tokenizer = (
            Tokenizer.from_file(args.tokenizer_file)
            if args.tokenizer_file
            else Tokenizer.from_pretrained(TOKENIZER_MODEL, revision=TOKENIZER_REVISION)
        )
    cases = builtin_cases(include_tokens=args.token_tests)
    if args.rust_bin:
        adapter = RecipeRustAdapter(args.rust_bin, tokenizer_path=args.tokenizer_file)
        reports = _run(adapter, cases)
    elif args.http:
        with LoopbackRecipeServer(cases, tokenizer) as server:
            adapter = server.adapter
            reports = _run(adapter, cases)
    else:
        adapter = RecipePythonAdapter(tokenizer)
        reports = _run(adapter, cases)
    failures = sum(len(report.failures) for report in reports)
    result = {
        "adapter": adapter.name,
        "cases": [report.as_dict() for report in reports],
        "summary": {
            "cases": len(reports),
            "runs": sum(len(report.runs) for report in reports),
            "failures": failures,
        },
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)
