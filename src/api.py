"""Expose the local search and answer pipeline over HTTP."""

import sqlite3
from collections.abc import Callable
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .generation.answering import run_generation
from .generation.qwen import (
    DEFAULT_CONTEXT_TOKENS, DEFAULT_NEW_TOKENS, QwenGenerator,
)
from .models import UnansweredQuestion
from .retrieval.search import run_search

MAX_REQUEST_BYTES = 16_384


class QueryRequest(BaseModel):
    """Validate a small local search or answer request."""

    model_config = ConfigDict(extra="forbid")
    question: str = Field(max_length=8192)
    k: int = Field(default=5, ge=0, le=100, strict=True)


class ErrorResponse(BaseModel):
    """Describe a failed request."""

    error: str


def serve_local(
    port: int, index_path: Path, model_name: str, mode: str,
    cache_path: Path | None,
) -> None:
    """Serve loopback requests serially and reuse one lazy CPU model."""
    @lru_cache(maxsize=1)
    def generator() -> QwenGenerator:
        return QwenGenerator(
            model_name, DEFAULT_CONTEXT_TOKENS, DEFAULT_NEW_TOKENS,
        )

    def handle(path: str, request: QueryRequest) -> BaseModel:
        results = run_search(
            index_path, [UnansweredQuestion(question=request.question)],
            request.k, mode=mode, cache_path=cache_path,
        )
        return results if path == "/search" else run_generation(
            results, generator_factory=generator,
        )

    with HTTPServer(("127.0.0.1", port), _handler(handle)) as server:
        print(f"Serving on http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def _handler(
    handle: Callable[[str, QueryRequest], BaseModel],
) -> type[BaseHTTPRequestHandler]:
    """Bind the retrieval pipeline to an HTTP request handler."""
    class Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            self.request.settimeout(10)
            super().setup()

        def do_POST(self) -> None:
            """Validate a request and return the existing pipeline schema."""
            if self.path not in ("/search", "/answer"):
                self._send(HTTPStatus.NOT_FOUND, ErrorResponse(
                    error="Use POST /search or POST /answer",
                ))
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_REQUEST_BYTES:
                    raise ValueError("Invalid request body size")
                request = QueryRequest.model_validate_json(
                    self.rfile.read(length),
                )
            except (ValueError, OSError, ValidationError) as error:
                self._send(
                    HTTPStatus.BAD_REQUEST, ErrorResponse(error=str(error)),
                )
                return
            try:
                response = handle(self.path, request)
            except (OSError, sqlite3.Error, ValueError, ImportError,
                    RuntimeError, TypeError, OverflowError) as error:
                self._send(
                    HTTPStatus.SERVICE_UNAVAILABLE,
                    ErrorResponse(error=str(error)),
                )
                return
            self._send(HTTPStatus.OK, response)

        def _send(self, status: HTTPStatus, body: BaseModel) -> None:
            payload = body.model_dump_json().encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    return Handler
