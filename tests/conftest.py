from __future__ import annotations

import json
import time
from typing import AsyncIterator

import httpx
import pytest


class FakeBackend:
    """In-memory stand-in for LlamaServerProcess used in unit tests."""

    def __init__(self, entry, cfg, responder=None):
        self.entry = entry
        self.name = entry.name
        self.base_url = "http://fake"
        self.last_used = time.monotonic()
        self.closed = False
        self.started = False
        self._responder = responder or (
            lambda payload: {
                "choices": [
                    {"message": {"role": "assistant", "content": "hello"}}
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        )

    async def start(self) -> None:
        self.started = True

    async def is_ready(self) -> bool:
        return self.started and not self.closed

    async def request(self, method, path, *, json=None, timeout=None):
        self.last_used = time.monotonic()
        if path == "/v1/embeddings":
            inputs = json["input"] if json else [""]
            body = {
                "data": [
                    {"index": i, "embedding": [0.1, 0.2, 0.3]}
                    for i in range(len(inputs))
                ],
                "usage": {
                    "prompt_tokens": len(inputs),
                    "total_tokens": len(inputs),
                },
            }
            return httpx.Response(200, json=body)
        body = self._responder(json)
        return httpx.Response(200, json=body)

    async def stream(self, method, path, *, json=None) -> AsyncIterator[bytes]:
        yield b"data: " + json_bytes(self._responder(json)) + b"\n\n"
        yield b"data: [DONE]\n\n"

    async def close(self) -> None:
        self.closed = True


def json_bytes(obj) -> bytes:
    return json.dumps(obj).encode("utf-8")


@pytest.fixture
def fake_factory():
    """Returns a factory tied to a list of created FakeBackends."""
    created: list[FakeBackend] = []

    def factory(entry, cfg):
        fb = FakeBackend(entry, cfg)
        created.append(fb)
        return fb

    factory.created = created  # type: ignore[attr-defined]
    return factory
