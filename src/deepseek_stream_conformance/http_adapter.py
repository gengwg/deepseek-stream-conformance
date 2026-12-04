"""Loopback-only HTTP transport for exercising the real SSE request path."""

from __future__ import annotations

import ipaddress
import json
from collections.abc import Sequence
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from deepseek_recipe import ConversionError, Tokenizer

from .conformance import Adapter, Case, Chunking
from .protocols import PROTOCOL_SPECS, ResponseProtocol
from .recipe_python import RecipePythonAdapter

CASE_HEADER = "X-Conformance-Case"
CUTS_HEADER = "X-Conformance-Cuts"
MAX_REQUEST_BYTES = 64 * 1024
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
TIMEOUT_SECONDS = 5


class _NoRedirectHandler(HTTPRedirectHandler):
    """Reject redirects instead of revalidating a second request target."""

    def redirect_request(self, *_args: object, **_kwargs: object) -> None:
        return None


_OPENER = build_opener(ProxyHandler({}), _NoRedirectHandler())


class LoopbackHttpAdapter:
    """Send cases to a loopback HTTP endpoint with explicit test controls."""

    def __init__(self, endpoint: str, implementation_name: str) -> None:
        parsed = urlsplit(endpoint)
        try:
            loopback = ipaddress.ip_address(parsed.hostname or "").is_loopback
        except ValueError:
            loopback = False
        if (
            parsed.scheme != "http"
            or not loopback
            or parsed.username is not None
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "endpoint must be an HTTP URL on a numeric loopback address"
            )
        self._endpoint = endpoint.rstrip("/")
        self._name = f"http+{implementation_name}"

    @property
    def name(self) -> str:
        """Identify HTTP transport and the server-side implementation."""
        return self._name

    def run(self, case: Case, chunking: Chunking) -> bytes:
        """POST one case and return its bounded SSE response."""
        request = Request(
            f"{self._endpoint}{PROTOCOL_SPECS[case.protocol].path}",
            data=json.dumps(case.request).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                CASE_HEADER: case.id,
                CUTS_HEADER: json.dumps(chunking.cuts),
            },
            method="POST",
        )
        with _OPENER.open(request, timeout=TIMEOUT_SECONDS) as response:
            if response.headers.get_content_type() != "text/event-stream":
                raise ValueError("response is not text/event-stream")
            stream = response.read(MAX_RESPONSE_BYTES + 1)
        if len(stream) > MAX_RESPONSE_BYTES:
            raise ValueError("SSE response exceeds the size limit")
        return stream


class _RequestError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


class LoopbackRecipeServer:
    """A disposable HTTP server that executes registered cases through deepseek-recipe."""

    def __init__(
        self,
        cases: Sequence[Case],
        tokenizer: Tokenizer | None = None,
        *,
        request_timeout: float = TIMEOUT_SECONDS,
    ) -> None:
        if request_timeout <= 0:
            raise ValueError("request_timeout must be positive")
        self._request_timeout = request_timeout
        self._cases = {case.id: case for case in cases}
        if len(self._cases) != len(cases):
            raise ValueError("case names must be unique")
        self._recipe = RecipePythonAdapter(tokenizer)
        self._server = HTTPServer(("127.0.0.1", 0), self._handler_type())
        self._thread = Thread(target=self._server.serve_forever, daemon=True)

    @property
    def endpoint(self) -> str:
        """Return the loopback server's base URL."""
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def endpoint_for(self, protocol: ResponseProtocol) -> str:
        """Return the loopback endpoint for one response protocol."""
        return f"{self.endpoint}{PROTOCOL_SPECS[protocol].path}"

    @property
    def adapter(self) -> Adapter:
        """Return a client configured for this server."""
        return LoopbackHttpAdapter(self.endpoint, self._recipe.name)

    def __enter__(self) -> LoopbackRecipeServer:  # noqa: PYI034 - Python 3.10 has no Self
        """Start serving on a background thread."""
        self._thread.start()
        return self

    def __exit__(self, *_exception: object) -> None:
        """Stop serving and release the listening socket."""
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=TIMEOUT_SECONDS)
        if self._thread.is_alive():
            raise RuntimeError("loopback server did not stop")

    def _handler_type(self) -> type[BaseHTTPRequestHandler]:
        cases = self._cases
        recipe = self._recipe
        request_timeout = self._request_timeout

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = request_timeout
            server_version = "DeepSeekConformance"
            sys_version = ""

            def do_POST(self) -> None:
                try:
                    case, chunking = self._read_request()
                except _RequestError as error:
                    self._send_json(error.status, error.message)
                    return
                except OSError:
                    self._send_json(408, "request timed out")
                    return
                try:
                    stream = recipe.run(case, chunking)
                except ConversionError:
                    self._send_json(400, "invalid protocol request")
                    return
                except Exception:  # noqa: BLE001 - do not expose adapter internals over HTTP
                    self._send_json(500, "conformance execution failed")
                    return
                self._send_bytes(200, stream, "text/event-stream; charset=utf-8")

            def _read_request(self) -> tuple[Case, Chunking]:
                case_name = self.headers.get(CASE_HEADER)
                if case_name not in cases:
                    raise _RequestError(400, "unknown conformance case")
                case = cases[case_name]
                if self.path != PROTOCOL_SPECS[case.protocol].path:
                    raise _RequestError(404, "not found")
                try:
                    cuts = json.loads(self.headers.get(CUTS_HEADER, ""))
                except json.JSONDecodeError as error:
                    raise _RequestError(400, "invalid chunking controls") from error
                if not isinstance(cuts, list) or any(
                    type(cut) is not int for cut in cuts
                ):
                    raise _RequestError(400, "invalid chunking controls")
                if (
                    any(cut <= 0 or cut >= case.source_length for cut in cuts)
                    or sorted(set(cuts)) != cuts
                ):
                    raise _RequestError(400, "invalid chunking controls")
                request = self._read_json_body()
                return replace(case, request=request), Chunking("http", tuple(cuts))

            def _read_json_body(self) -> dict:
                try:
                    length = int(self.headers.get("Content-Length", ""))
                except ValueError as error:
                    raise _RequestError(400, "invalid Content-Length") from error
                if length < 0 or length > MAX_REQUEST_BYTES:
                    raise _RequestError(400, "request body exceeds the size limit")
                body = self.rfile.read(length)
                if len(body) != length:
                    raise _RequestError(400, "incomplete request body")
                try:
                    request = json.loads(body)
                except (UnicodeDecodeError, json.JSONDecodeError) as error:
                    raise _RequestError(400, "invalid JSON request") from error
                if not isinstance(request, dict):
                    raise _RequestError(400, "JSON request must be an object")
                return request

            def _send_json(self, status: int, message: str) -> None:
                body = json.dumps({"error": message}).encode("utf-8")
                self._send_bytes(status, body, "application/json; charset=utf-8")

            def _send_bytes(self, status: int, body: bytes, content_type: str) -> None:
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                self.close_connection = True

            def log_message(self, _format: str, *_args: object) -> None:
                """Keep request contents and controls out of logs."""

        return Handler
