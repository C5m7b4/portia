import pytest

from portia.core.pool import HotPool, PoolManager
from portia.schemas import ModelEntry, PoolConfig


def _entry(name: str, tmp_path) -> ModelEntry:
    return ModelEntry(name=name, gguf_path=tmp_path / f"{name}.gguf")


@pytest.mark.asyncio
async def test_acquire_reuses(tmp_path, fake_factory):
    pool = HotPool(PoolConfig(max_hot=2), factory=fake_factory)
    e = _entry("a", tmp_path)
    b1 = await pool.acquire(e)
    b2 = await pool.acquire(e)
    assert b1 is b2
    assert len(fake_factory.created) == 1
    await pool.stop()


@pytest.mark.asyncio
async def test_lru_evicts_when_full(tmp_path, fake_factory):
    pool = HotPool(PoolConfig(max_hot=2), factory=fake_factory)
    a = await pool.acquire(_entry("a", tmp_path))
    b = await pool.acquire(_entry("b", tmp_path))
    # Touch 'a' so 'b' becomes LRU.
    await pool.acquire(_entry("a", tmp_path))
    await pool.acquire(_entry("c", tmp_path))  # forces eviction of 'b'
    assert b.closed is True
    assert a.closed is False
    names = [item["name"] for item in pool.status()]
    assert set(names) == {"a", "c"}
    await pool.stop()


@pytest.mark.asyncio
async def test_unload(tmp_path, fake_factory):
    pool = HotPool(PoolConfig(max_hot=2), factory=fake_factory)
    await pool.acquire(_entry("a", tmp_path))
    assert await pool.unload("a") is True
    assert await pool.unload("a") is False
    await pool.stop()


@pytest.mark.asyncio
async def test_manager_splits_chat_and_embed(tmp_path, fake_factory):
    mgr = PoolManager(PoolConfig(max_hot=1, max_hot_embed=1), factory=fake_factory)
    chat = ModelEntry(name="c", gguf_path=tmp_path / "c.gguf", kind="chat")
    emb = ModelEntry(name="e", gguf_path=tmp_path / "e.gguf", kind="embed")
    bc = await mgr.acquire(chat)
    be = await mgr.acquire(emb)
    # Both live concurrently — embed does not evict chat.
    assert bc.closed is False
    assert be.closed is False
    status = mgr.status()
    assert [h["name"] for h in status["chat"]["hot"]] == ["c"]
    assert [h["name"] for h in status["embed"]["hot"]] == ["e"]
    await mgr.stop()
