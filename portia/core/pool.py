"""LRU-bounded pool of live backend processes."""

from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from pathlib import Path
from typing import Awaitable, Callable

from portia.backend.base import Backend
from portia.backend.llama_server import LlamaServerProcess
from portia.schemas import ModelEntry, PoolConfig

log = logging.getLogger(__name__)

BackendFactory = Callable[[ModelEntry, PoolConfig], Backend]


def _default_factory(entry: ModelEntry, cfg: PoolConfig) -> Backend:
    return LlamaServerProcess(entry, cfg)  # type: ignore[return-value]


def make_default_factory(log_dir: Path) -> BackendFactory:
    def factory(entry: ModelEntry, cfg: PoolConfig) -> Backend:
        return LlamaServerProcess(entry, cfg, log_dir=log_dir)  # type: ignore[return-value]
    return factory


class PoolManager:
    """Owns one HotPool per model kind. Chat and embed models are budgeted
    independently so an embedding server doesn't evict your chat model."""

    def __init__(
        self,
        cfg: PoolConfig,
        factory: BackendFactory | None = None,
    ):
        self.cfg = cfg
        chat_cfg = cfg.model_copy(update={"max_hot": cfg.max_hot})
        embed_cfg = cfg.model_copy(update={"max_hot": cfg.max_hot_embed})
        self.chat = HotPool(chat_cfg, factory=factory)
        self.embed = HotPool(embed_cfg, factory=factory)

    def for_kind(self, kind: str) -> HotPool:
        return self.embed if kind == "embed" else self.chat

    async def start(self) -> None:
        await self.chat.start()
        await self.embed.start()

    async def stop(self) -> None:
        await self.chat.stop()
        await self.embed.stop()

    async def acquire(self, entry: ModelEntry) -> Backend:
        return await self.for_kind(entry.kind).acquire(entry)

    async def unload(self, name: str) -> bool:
        # Try both since name alone doesn't tell us which pool.
        return (await self.chat.unload(name)) or (await self.embed.unload(name))

    def status(self) -> dict:
        return {
            "chat": {"capacity": self.cfg.max_hot, "hot": self.chat.status()},
            "embed": {
                "capacity": self.cfg.max_hot_embed,
                "hot": self.embed.status(),
            },
        }


class HotPool:
    """Keeps at most ``cfg.max_hot`` backends alive; LRU-evicts on demand."""

    def __init__(
        self,
        cfg: PoolConfig,
        factory: BackendFactory | None = None,
    ):
        self.cfg = cfg
        self._factory: BackendFactory = factory or _default_factory
        self._hot: OrderedDict[str, Backend] = OrderedDict()
        self._lock = asyncio.Lock()
        self._reaper_task: asyncio.Task | None = None

    async def start(self) -> None:
        if self._reaper_task is None:
            self._reaper_task = asyncio.create_task(self._reaper_loop())

    async def stop(self) -> None:
        if self._reaper_task:
            self._reaper_task.cancel()
            try:
                await self._reaper_task
            except (asyncio.CancelledError, Exception):
                pass
            self._reaper_task = None
        async with self._lock:
            for name, b in list(self._hot.items()):
                log.info("shutting down backend %s", name)
                try:
                    await b.close()
                except Exception:  # noqa: BLE001
                    log.exception("error closing backend %s", name)
            self._hot.clear()

    async def acquire(self, entry: ModelEntry) -> Backend:
        async with self._lock:
            if entry.name in self._hot:
                self._hot.move_to_end(entry.name)
                return self._hot[entry.name]

            while len(self._hot) >= self.cfg.max_hot:
                victim_name, victim = self._hot.popitem(last=False)
                log.info("evicting LRU backend %s", victim_name)
                try:
                    await victim.close()
                except Exception:  # noqa: BLE001
                    log.exception("error closing evicted backend %s", victim_name)

            backend = self._factory(entry, self.cfg)
            start = getattr(backend, "start", None)
            if callable(start):
                res = start()
                if isinstance(res, Awaitable):
                    await res
            self._hot[entry.name] = backend
            return backend

    async def unload(self, name: str) -> bool:
        async with self._lock:
            b = self._hot.pop(name, None)
        if b is None:
            return False
        await b.close()
        return True

    def status(self) -> list[dict]:
        out = []
        for name, b in self._hot.items():
            last = getattr(b, "last_used", None)
            out.append(
                {
                    "name": name,
                    "base_url": getattr(b, "base_url", None),
                    "idle_seconds": (time.monotonic() - last) if last else None,
                }
            )
        return out

    async def _reaper_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(30)
                await self._reap_once()
        except asyncio.CancelledError:
            return

    async def _reap_once(self) -> None:
        now = time.monotonic()
        threshold = self.cfg.idle_evict_seconds
        to_kill: list[str] = []
        async with self._lock:
            for name, b in list(self._hot.items()):
                last = getattr(b, "last_used", None)
                if last is not None and (now - last) > threshold:
                    to_kill.append(name)
            for name in to_kill:
                b = self._hot.pop(name, None)
                if b:
                    log.info("idle-evicting backend %s", name)
                    try:
                        await b.close()
                    except Exception:  # noqa: BLE001
                        log.exception("error closing %s", name)
