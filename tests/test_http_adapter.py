"""Real loopback HTTP tests and request-boundary abuse cases."""

import json
import os
import socket
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import pytest

from deepseek_stream_conformance.conformance import Chunking, run_case
from deepseek_stream_conformance.corpus import PLAIN_TEXT_CASE, builtin_cases
from deepseek_stream_conformance.http_adapter import (
    CASE_HEADER,
    CUTS_HEADER,
    MAX_REQUEST_BYTES,
    LoopbackHttpAdapter,
    LoopbackRecipeServer,
)


@pytest.fixture(scope="module")
def server():
    with LoopbackRecipeServer(builtin_cases()) as running:
        yield running


@contextmanager
def redirect_server(location: str):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            self.send_response(302)
            self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        def log_message(self, _format, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("case", builtin_cases(), ids=lambda case: case.id)
def test_http_cases_use_the_real_request_path(server, case):
    per_unit = Chunking("per-unit", tuple(range(1, case.source_length)))
    report = run_case(server.adapter, case, (per_unit,))
    assert not report.failures, report.as_dict()


def test_server_rejects_an_unknown_case(server):
    with pytest.raises(HTTPError) as caught:
        server.adapter.run(replace(PLAIN_TEXT_CASE, name="missing"), Chunking("whole"))
    assert caught.value.code == 400
    caught.value.close()


def test_server_rejects_invalid_chunking_controls(server):
    with pytest.raises(HTTPError) as caught:
        server.adapter.run(PLAIN_TEXT_CASE, Chunking("invalid", (999,)))
    assert caught.value.code == 400
    caught.value.close()


def test_server_rejects_an_oversized_request_body(server):
    request = Request(
        server.endpoint_for(PLAIN_TEXT_CASE.protocol),
        data=b" " * (MAX_REQUEST_BYTES + 1),
        headers={
            "Content-Type": "application/json",
            CASE_HEADER: PLAIN_TEXT_CASE.id,
            CUTS_HEADER: json.dumps([]),
        },
        method="POST",
    )
    with pytest.raises(HTTPError) as caught:
        urlopen(request, timeout=5)
    assert caught.value.code == 400
    assert json.loads(caught.value.read()) == {
        "error": "request body exceeds the size limit"
    }
    caught.value.close()


def test_http_adapter_rejects_non_loopback_endpoints():
    with pytest.raises(ValueError, match="loopback"):
        LoopbackHttpAdapter("https://example.com/v1/chat/completions", "external")


def test_http_adapter_ignores_ambient_proxy_settings(server):
    proxies = {
        key: "http://127.0.0.1:1"
        for key in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY")
    }
    with patch.dict(os.environ, proxies, clear=False):
        for key in ("no_proxy", "NO_PROXY"):
            os.environ.pop(key, None)
        report = run_case(server.adapter, PLAIN_TEXT_CASE, (Chunking("whole"),))
    assert not report.failures, report.as_dict()


def test_http_adapter_rejects_redirects():
    with redirect_server("http://localhost:1/v1/chat/completions") as endpoint:
        adapter = LoopbackHttpAdapter(endpoint, "redirect-test")
        with pytest.raises(HTTPError) as caught:
            adapter.run(PLAIN_TEXT_CASE, Chunking("whole"))
    assert caught.value.code == 302
    caught.value.close()


def test_incomplete_body_times_out_and_server_stops():
    server = LoopbackRecipeServer([PLAIN_TEXT_CASE], request_timeout=0.1)
    with server:
        address = urlsplit(server.endpoint)
        client = socket.create_connection((address.hostname, address.port), timeout=1)
        try:
            client.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Type: application/json\r\n"
                + f"{CASE_HEADER}: {PLAIN_TEXT_CASE.id}\r\n".encode()
                + f"{CUTS_HEADER}: []\r\n".encode()
                + b"Content-Length: 100\r\n\r\n"
            )
            client.settimeout(2)
            response = client.recv(4096)
            assert b" 408 " in response
        finally:
            client.close()
