# Compatibility evidence

Measured on 2026-12-04 UTC with `deepseek-recipe` 0.2.0. The token-enabled corpus excludes the intentionally failing self-closing-parameter negative control. Every run compared the result with both the explicit semantic expectation and the whole-chunk baseline; every SSE stream was also decoded at one-byte transport chunks.

| Execution path | Cases | Runs | Failures |
| --- | ---: | ---: | ---: |
| Python binding, direct | 15 | 855 | 0 |
| Python binding, real loopback HTTP | 15 | 855 | 0 |
| Independent Rust adapter, direct | 15 | 855 | 0 |

The 15 cases are five transcripts projected into Chat Completions, Responses, and Messages: plain text, Unicode tool calls, implicit end of stream, ordinary token IDs spelling `</think>`, and the actual thinking control token. Token runs used the official DeepSeek-V4.1-Flash-1017 tokenizer at revision `08c8657f02291e11b6f6b63e0e16014f8e748518`. Without the two token transcripts, each execution path has 9 cases and 807 runs.

The release Rust binary also passed the focused integration suite of 18 tests, which covers all protocols, the published-version malformed-argument control, and token identity. Python lint, Rust fmt/clippy, Python 3.10 compatibility tests, source/wheel builds, and `uv audit` passed. The source archive includes the Rust adapter, tests, and these reports.

See [PR #71 validation](upstream-pr71.md) for the upstream self-closing-parameter fix. These results cover the documented corpus only; they are not model-quality, performance, or independent inference-engine benchmarks.
