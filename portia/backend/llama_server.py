"""Subprocess wrapper around `llama-server` (from llama.cpp)."""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import AsyncIterator

import httpx

from portia.schemas import ModelEntry, PoolConfig

log = logging.getLogger(__name__)


def _find_free_port(start: int) -> int:
    for port in range(start, start + 500):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"no free port in [{start}, {start + 500})")


class LlamaServerProcess:
    """Owns one llama-server child and an httpx client pointed at it."""

    def __init__(
        self,
        entry: ModelEntry,
        pool_cfg: PoolConfig,
        log_dir: Path | None = None,
    ):
        self.entry = entry
        self.name = entry.name
        self.pool_cfg = pool_cfg
        self.port = _find_free_port(pool_cfg.port_range_start)
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._proc: subprocess.Popen | None = None
        self._client: httpx.AsyncClient | None = None
        self._log_path: Path | None = None
        self._log_file = None
        self.last_used: float = time.monotonic()
        self.started_at: float | None = None
        self._log_dir = Path(log_dir) if log_dir else Path("logs")

    # ---- lifecycle ----

    def _build_argv(self) -> list[str]:
        e = self.entry
        argv = [
            self.pool_cfg.llama_server_bin,
            "--model", str(e.gguf_path),
            "--ctx-size", str(e.context_size),
            "--n-gpu-layers", str(e.gpu_layers),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--log-disable",
        ]
        if e.kind == "embed":
            argv += ["--embeddings"]
            argv += ["--pooling", e.pooling or "mean"]
        if e.flash_attn:
            argv += ["-fa", "on"]
        if e.cache_type_k:
            argv += ["--cache-type-k", e.cache_type_k]
        if e.cache_type_v:
            argv += ["--cache-type-v", e.cache_type_v]
        if e.chat_template:
            argv += ["--chat-template", e.chat_template]
        argv += e.server_args
        return argv

    async def start(self) -> None:
        argv = self._build_argv()
        self._log_dir.mkdir(parents=True, exist_ok=True)
        self._log_path = self._log_dir / f"llama-server-{self.name}.log"
        self._log_file = open(self._log_path, "ab", buffering=0)
        header = (
            f"\n=== spawn {time.strftime('%Y-%m-%d %H:%M:%S')} "
            f"pid={os.getpid()} port={self.port} ===\n"
            f"argv: {' '.join(argv)}\n"
        ).encode("utf-8")
        self._log_file.write(header)
        log.info("spawn llama-server (%s) -> %s", self.name, self._log_path)
        creationflags = 0
        if sys.platform == "win32":
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
        try:
            self._proc = subprocess.Popen(
                argv,
                stdout=self._log_file,
                stderr=subprocess.STDOUT,
                creationflags=creationflags,
            )
        except FileNotFoundError as e:
            raise RuntimeError(
                f"llama-server binary not found: '{argv[0]}'. "
                f"Set pool.llama_server_bin in models.yaml or put it on PATH."
            ) from e
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=None)
        try:
            await self._await_ready()
        except Exception:
            tail = self._tail_log(40)
            raise RuntimeError(
                f"llama-server for {self.name} failed to start. "
                f"Log: {self._log_path}\n--- last lines ---\n{tail}"
            ) from None
        self.started_at = time.monotonic()

    async def _await_ready(self) -> None:
        deadline = time.monotonic() + self.pool_cfg.startup_timeout_seconds
        assert self._client is not None
        while time.monotonic() < deadline:
            if self._proc and self._proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited early with code {self._proc.returncode}"
                )
            try:
                r = await self._client.get("/health", timeout=2.0)
                if r.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.5)
        raise TimeoutError(f"llama-server for {self.name} failed to become ready")

    async def is_ready(self) -> bool:
        if not self._client or not self._proc or self._proc.poll() is not None:
            return False
        try:
            r = await self._client.get("/health", timeout=2.0)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)
        self._proc = None
        if self._log_file:
            try:
                self._log_file.close()
            except Exception:  # noqa: BLE001
                pass
            self._log_file = None

    def _tail_log(self, n: int) -> str:
        if not self._log_path or not self._log_path.exists():
            return "(no log captured)"
        try:
            lines = self._log_path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
        except OSError:
            return "(log unreadable)"
        return "\n".join(lines[-n:])

    # ---- proxy ----

    async def request(
        self,
        method: str,
        path: str,
        *,
        json: dict | None = None,
        timeout: float | None = None,
    ) -> httpx.Response:
        assert self._client is not None, "backend not started"
        self.last_used = time.monotonic()
        return await self._client.request(method, path, json=json, timeout=timeout)

    async def stream(
        self,
        method: str,
        path: str,
        *,
        json: dict | None = None,
    ) -> AsyncIterator[bytes]:
        assert self._client is not None, "backend not started"
        self.last_used = time.monotonic()
        async with self._client.stream(method, path, json=json, timeout=None) as r:
            async for chunk in r.aiter_bytes():
                yield chunk
