# DeepSeek Stream Conformance

An unofficial, CPU-first conformance runner for DeepSeek streaming implementations. It executes deterministic model-output transcripts through the real `deepseek-recipe` Python binding and compares Chat Completions, OpenAI Responses, and Anthropic Messages events through one semantic oracle, without model weights, a GPU, or an API key.

The MVP checks whole, per-unit, and every two-way inference split. It also decodes each generated SSE stream one byte at a time to catch transport-boundary changes. Comparisons cover content, reasoning content, parsed tool calls, and finish reason; response IDs, timestamps, and raw delta boundaries are intentionally excluded.

## Run

Python 3.10 or later and `uv` are required.

```sh
uv sync
uv run pytest
uv run deepseek-stream-conformance
uv run deepseek-stream-conformance --http
```

The command prints a JSON report and exits nonzero if any run raises an error, differs from the expected semantics, or differs from the whole-chunk baseline. A successful report contains the number of executions and no failure entries. `--http` sends real HTTP requests through a disposable server bound to `127.0.0.1`; it makes no external connections.

Include token-identity cases with:

```sh
uv run deepseek-stream-conformance --token-tests
DEEPSEEK_STREAM_CONFORMANCE_ONLINE=1 uv run pytest
```

These options download and cache the official DeepSeek-V4.1-Flash-1017 tokenizer at a pinned revision. Ordinary tests and the default command are fully local after `uv sync`. Pass `--tokenizer-file /path/to/tokenizer.json` with `--token-tests` to use a local tokenizer instead.

## Independent Rust adapter

The `rust-adapter` binary executes the same jobs directly through the public Rust API. It uses only the protocol crates and does not require OpenCV, model weights, or a GPU. Rust 1.97.1 is pinned in `rust-adapter/rust-toolchain.toml`.

```sh
cargo build --release --manifest-path rust-adapter/Cargo.toml --locked
uv run deepseek-stream-conformance \
  --rust-bin rust-adapter/target/release/deepseek-stream-conformance-adapter
uv run deepseek-stream-conformance \
  --rust-bin rust-adapter/target/release/deepseek-stream-conformance-adapter \
  --token-tests --tokenizer-file /path/to/tokenizer.json
```

`--rust-bin` is a direct subprocess mode and cannot be combined with `--http`. The Rust integration tests use `DEEPSEEK_STREAM_CONFORMANCE_RUST_BIN` for the binary and `DEEPSEEK_STREAM_CONFORMANCE_TOKENIZER_FILE` for optional token cases.

## Continuous integration

`.github/workflows/ci.yml` runs offline tests on Python 3.10–3.14, Ruff, `uv audit`, and package builds. The Rust job runs fmt, clippy, and the full integration suite with a SHA-256-verified official tokenizer. Actions and tool versions are pinned, checkout credentials are disabled, and the workflow has read-only repository permissions. It does not publish artifacts.

## Corpus

- Plain text across every two-way character split.
- A Unicode DSML tool call with valid JSON arguments.
- Inference that ends without an explicit finish chunk.
- Optional ordinary token IDs spelling `</think>`, which must remain reasoning text.
- Optional control token `128822`, which must end reasoning and switch subsequent output to content.

The tests also include a self-closing DSML parameter as a negative control in all three protocols. The runner must report its malformed arguments rather than accept a successful tool-call finish as proof of correctness. This reproduces [deepseek-recipe issue #61](https://github.com/deepseek-ai/deepseek-recipe/issues/61); it is not part of the default passing CLI corpus. The independent Rust adapter also [validates the fix in PR #71](docs/upstream-pr71.md).

## Scope and extension point

`RecipePythonAdapter` executes all three protocols in process and preserves named SSE events. `LoopbackHttpAdapter` and `LoopbackRecipeServer` exercise the same implementation through real HTTP request and SSE response paths. The server accepts bounded JSON requests with socket timeouts, validates its test controls, and emits generic errors without request logging. The client ignores ambient proxy settings and rejects redirects. Its `X-Conformance-Case` and `X-Conformance-Cuts` headers select deterministic inference input; they are test controls, not DeepSeek API fields.

The three protocols share the same Rust core and are not independent inference engines. `RecipeRustAdapter` provides an independent public-API path: it executes the Rust crate directly rather than through the Python bindings, allowing the corpus to detect binding and transport differences. The `Adapter` protocol accepts a case and chunking and returns protocol SSE bytes, allowing another HTTP or Rust adapter to reuse the corpus and semantic comparisons. An additional implementation should execute the real path rather than a mock of its own behavior. Current results are recorded in [Compatibility evidence](docs/compatibility.md).

Upstream [PR #29](https://github.com/deepseek-ai/deepseek-recipe/pull/29) already proposes parser-level chunk and end-of-stream coverage. This project instead starts at the public Python binding and SSE output, including cross-transport normalization and token identity. Generally useful failures should be reduced and reported upstream before expanding a standalone compatibility matrix.

## License

[MIT](LICENSE)
