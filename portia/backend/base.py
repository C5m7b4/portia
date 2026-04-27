"""Abstract backend. Portia treats any live inference process as a Backend."""

from __future__ import annotations

from typing import AsyncIterator, Protocol

import httpx


class Backend(Protocol):
    name: str
    base_url: str

    async def is_ready(self) -> bool: ...

    async def request(
        self,
        method: str,
        path: str,
        *,
        json: dict | None = None,
        timeout: float | None = None,
    ) -> httpx.Response: ...

    async def stream(
        self,
        method: str,
        path: str,
        *,
        json: dict | None = None,
    ) -> AsyncIterator[bytes]: ...

    async def close(self) -> None: ...
