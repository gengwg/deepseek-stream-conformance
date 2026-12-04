# PR 71 validation

Validated on 2026-12-04 UTC against [deepseek-recipe PR #71](https://github.com/deepseek-ai/deepseek-recipe/pull/71) at commit [`6fd6fdf14bedfee87f5e3f04b50239f86dc22df1`](https://github.com/deepseek-ai/deepseek-recipe/commit/6fd6fdf14bedfee87f5e3f04b50239f86dc22df1). The adapter was built from that source without OpenCV; no Python binding or model inference was involved.

The self-closing DSML parameter case ran through the independent Rust adapter in Chat Completions, Responses, and Messages. Each protocol ran once with the whole transcript and once with one inference chunk per character. All six runs passed: the string parameter produced `""`, the non-string parameter produced `null`, the arguments were valid JSON, and the normalized finish reason was `tool_calls`.

The published `0.2.0` baseline fails the same case in all three protocols because the arguments remain malformed as `{"location": `. The conformance tests retain this as a negative control rather than accepting the tool-call finish reason as success.

This is local evidence for coordination with the existing PR, not a request to open a duplicate issue. The validation did not run the upstream project's full test suite or review the implementation outside this behavior.
