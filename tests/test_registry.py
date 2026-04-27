from pathlib import Path

import pytest
import yaml

from portia.registry import Registry
from portia.schemas import ModelEntry


def _write(path: Path, data: dict) -> None:
    path.write_text(yaml.safe_dump(data), encoding="utf-8")


def test_load_empty_registry(tmp_path):
    r = Registry(tmp_path / "nope.yaml")
    assert r.list_models() == []


def test_load_and_get(tmp_path):
    p = tmp_path / "models.yaml"
    _write(
        p,
        {
            "pool": {"max_hot": 1},
            "models": [
                {
                    "name": "m1",
                    "gguf_path": str(tmp_path / "m1.gguf"),
                    "context_size": 4096,
                }
            ],
        },
    )
    r = Registry(p)
    assert r.get("m1").name == "m1"
    assert r.data.pool.max_hot == 1


def test_tool_format_requires_supports_tools(tmp_path):
    with pytest.raises(Exception):
        ModelEntry(
            name="bad",
            gguf_path=tmp_path / "x.gguf",
            supports_tools=False,
            tool_format="qwen",
        )


def test_upsert_and_save(tmp_path):
    p = tmp_path / "models.yaml"
    _write(p, {"models": []})
    r = Registry(p)
    entry = ModelEntry(
        name="new",
        gguf_path=tmp_path / "new.gguf",
        supports_tools=True,
        tool_format="qwen",
    )
    r.upsert(entry)
    r2 = Registry(p)
    assert r2.get("new").name == "new"
    r.remove("new")
    assert Registry(p).list_models() == []
