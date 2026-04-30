"""Pydantic schemas for the registry and the OpenAI-compatible API."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


ToolFormat = Literal["qwen", "hermes", "llama31", "openai"]
ModelKind = Literal["chat", "embed"]


class SamplerDefaults(BaseModel):
    model_config = ConfigDict(extra="allow")
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repeat_penalty: float | None = None
    min_p: float | None = None


class ModelEntry(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    name: str
    gguf_path: Path
    kind: ModelKind = "chat"
    context_size: int = 8192
    gpu_layers: int = 0
    supports_tools: bool = False
    tool_format: ToolFormat | None = None
    chat_template: str | None = None
    pooling: Literal["none", "mean", "cls", "last", "rank"] | None = None
    flash_attn: bool = False
    cache_type_k: Literal["f32", "f16", "bf16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0"] | None = None
    cache_type_v: Literal["f32", "f16", "bf16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0"] | None = None
    defaults: SamplerDefaults = Field(default_factory=SamplerDefaults)
    server_args: list[str] = Field(default_factory=list)

    @field_validator("tool_format")
    @classmethod
    def _tool_format_requires_tools(cls, v, info):
        if v is not None and not info.data.get("supports_tools", False):
            raise ValueError("tool_format set but supports_tools is false")
        return v


class PoolConfig(BaseModel):
    max_hot: int = 2
    max_hot_embed: int = 1
    idle_evict_seconds: int = 900
    port_range_start: int = 18000
    llama_server_bin: str = "llama-server"
    startup_timeout_seconds: int = 120


class MCPServerConfig(BaseModel):
    name: str
    transport: Literal["stdio", "http"] = "stdio"
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None


class RegistryFile(BaseModel):
    """Root schema of models.yaml."""

    pool: PoolConfig = Field(default_factory=PoolConfig)
    models: list[ModelEntry] = Field(default_factory=list)
    mcp_servers: list[MCPServerConfig] = Field(default_factory=list)


# ---------- OpenAI-compatible DTOs ----------


class FunctionDef(BaseModel):
    name: str
    description: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)


class ToolDef(BaseModel):
    type: Literal["function"] = "function"
    function: FunctionDef


class FunctionCall(BaseModel):
    name: str
    arguments: str  # JSON string, per OpenAI spec


class ToolCall(BaseModel):
    id: str
    type: Literal["function"] = "function"
    function: FunctionCall


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] | None = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str
    messages: list[ChatMessage]
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    stream: bool = False
    stop: str | list[str] | None = None
    tools: list[ToolDef] | None = None
    tool_choice: str | dict[str, Any] | None = None
    seed: int | None = None


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str | None = None


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatChoice]
    usage: Usage = Field(default_factory=Usage)


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = 0
    owned_by: str = "portia"
    # Portia-specific fields — OpenAI clients ignore unknown keys.
    kind: ModelKind = "chat"
    supports_tools: bool = False
    tool_format: ToolFormat | None = None
    context_size: int | None = None


class ModelList(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]


# ---------- Embeddings ----------


class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str
    input: str | list[str]
    encoding_format: Literal["float", "base64"] = "float"


class EmbeddingData(BaseModel):
    object: Literal["embedding"] = "embedding"
    index: int
    embedding: list[float]


class EmbeddingResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[EmbeddingData]
    model: str
    usage: Usage = Field(default_factory=Usage)
