from __future__ import annotations

import pytest
import yaml
from fastapi.testclient import TestClient

from portia.api.app import create_app
from portia.config import Settings


@pytest.fixture
def app(tmp_path, monkeypatch):
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"x")
    registry_path = tmp_path / "models.yaml"
    embed_gguf = tmp_path / "e.gguf"
    embed_gguf.write_bytes(b"x")
    registry_path.write_text(
        yaml.safe_dump(
            {
                "pool": {"max_hot": 2, "llama_server_bin": "echo"},
                "models": [
                    {
                        "name": "m",
                        "gguf_path": str(gguf),
                        "supports_tools": True,
                        "tool_format": "qwen",
                    },
                    {
                        "name": "e",
                        "gguf_path": str(embed_gguf),
                        "kind": "embed",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    # Patch the backend factory used by the pool to avoid spawning llama-server.
    from portia.api import app as app_mod
    from tests.conftest import FakeBackend

    monkeypatch.setattr(
        app_mod, "make_default_factory", lambda _log_dir: (lambda e, c: FakeBackend(e, c))
    )

    settings = Settings(registry_path=registry_path)
    return create_app(settings)


def test_list_models(app):
    with TestClient(app) as client:
        r = client.get("/v1/models")
        assert r.status_code == 200
        data = r.json()
        by_id = {m["id"]: m for m in data["data"]}
        assert set(by_id) == {"e", "m"}
        assert by_id["m"]["supports_tools"] is True
        assert by_id["m"]["tool_format"] == "qwen"
        assert by_id["m"]["kind"] == "chat"
        assert by_id["e"]["kind"] == "embed"
        assert by_id["e"]["supports_tools"] is False


def test_cors_headers(app):
    with TestClient(app) as client:
        r = client.options(
            "/admin/models",
            headers={
                "Origin": "http://example.test",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert r.status_code == 200
        assert r.headers.get("access-control-allow-origin") in (
            "*",
            "http://example.test",
        )


def test_admin_health(app):
    with TestClient(app) as client:
        r = client.get("/admin/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


def test_chat_completion_plain(app):
    with TestClient(app) as client:
        r = client.post(
            "/v1/chat/completions",
            json={
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["choices"][0]["message"]["content"] == "hello"
        assert body["choices"][0]["finish_reason"] == "stop"


def test_unknown_model(app):
    with TestClient(app) as client:
        r = client.post(
            "/v1/chat/completions",
            json={"model": "nope", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 404


def test_embeddings(app):
    with TestClient(app) as client:
        r = client.post(
            "/v1/embeddings",
            json={"model": "e", "input": ["hello", "world"]},
        )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["model"] == "e"
        assert len(body["data"]) == 2
        assert body["data"][0]["embedding"] == [0.1, 0.2, 0.3]


def test_embed_model_rejects_chat(app):
    with TestClient(app) as client:
        r = client.post(
            "/v1/chat/completions",
            json={"model": "e", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 400


def test_chat_model_rejects_embeddings(app):
    with TestClient(app) as client:
        r = client.post(
            "/v1/embeddings",
            json={"model": "m", "input": "hi"},
        )
        assert r.status_code == 400


def test_admin_pool_shape(app):
    with TestClient(app) as client:
        r = client.get("/admin/pool")
        assert r.status_code == 200
        body = r.json()
        assert "chat" in body and "embed" in body
        assert "capacity" in body["chat"]
