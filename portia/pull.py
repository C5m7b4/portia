"""Download GGUF files from Hugging Face and register them in ``models.yaml``."""

from __future__ import annotations

import fnmatch
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from portia.registry import Registry
from portia.schemas import ModelEntry, ModelKind, SamplerDefaults, ToolFormat

SHARD_RE = re.compile(r"^(?P<stem>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.I)

log = logging.getLogger(__name__)


@dataclass
class ToolHeuristic:
    format: ToolFormat
    supports_tools: bool = True
    chat_template: str | None = None


_HEURISTICS: list[tuple[re.Pattern[str], ToolHeuristic]] = [
    # Rely on the GGUF's embedded chat template instead of an override —
    # modern quants ship the right one and llama-server picks it up.
    (re.compile(r"qwen", re.I), ToolHeuristic(format="qwen")),
    (re.compile(r"hermes", re.I), ToolHeuristic(format="hermes")),
    (re.compile(r"llama.?3\.1", re.I), ToolHeuristic(format="llama31")),
]

_EMBED_RE = re.compile(r"(nomic-embed|bge-|e5-|gte-|embed)", re.I)


def is_embedding_repo(name: str) -> bool:
    return _EMBED_RE.search(name) is not None


def guess_tool_format(name: str) -> ToolHeuristic | None:
    for pat, h in _HEURISTICS:
        if pat.search(name):
            return h
    return None


def _shard_match(filename: str) -> re.Match[str] | None:
    return SHARD_RE.match(filename.rsplit("/", 1)[-1])


def _group_files(repo_files: list[str]) -> dict[str, list[str]]:
    """Group sharded GGUFs by their stem. Returns {stem: [files sorted]}."""
    groups: dict[str, list[str]] = {}
    for f in repo_files:
        if not f.lower().endswith(".gguf"):
            continue
        base = f.rsplit("/", 1)[-1]
        m = _shard_match(base)
        if m:
            stem = m.group("stem")
            groups.setdefault(stem, []).append(f)
        else:
            groups.setdefault(base.removesuffix(".gguf"), []).append(f)
    for k in groups:
        groups[k].sort()
    return groups


def list_ggufs(repo_id: str, token: str | None = None) -> dict[str, list[str]]:
    """Return GGUF files in ``repo_id`` grouped by shard-stem."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    info = api.repo_info(repo_id=repo_id, repo_type="model")
    return _group_files([s.rfilename for s in (info.siblings or [])])


def _pick_gguf_group(
    groups: dict[str, list[str]], pattern: str | None
) -> tuple[str, list[str]]:
    """Pick a shard group. Returns (stem, sorted file list)."""
    if not groups:
        raise ValueError("repo has no .gguf files")

    items = list(groups.items())
    if pattern:
        items = [
            (stem, files)
            for stem, files in items
            if any(fnmatch.fnmatch(f.lower(), pattern.lower()) for f in files)
        ]
        if not items:
            raise ValueError(
                f"no .gguf matched pattern '{pattern}'. "
                f"Available stems: {sorted(groups)}"
            )

    # Reject mmproj (vision projector) by default unless user explicitly patterned it.
    if not pattern:
        items = [
            (stem, files) for stem, files in items if "mmproj" not in stem.lower()
        ] or items

    priority = ["q5_k_m", "q4_k_m", "q8_0", "q6_k", "q4_0"]
    for tag in priority:
        for stem, files in items:
            if tag in stem.lower():
                return stem, files
    return items[0]


def _slug(repo_id: str, filename: str) -> str:
    base = filename.rsplit("/", 1)[-1].removesuffix(".gguf")
    return re.sub(r"[^a-zA-Z0-9_.-]+", "-", base).strip("-").lower()


def pull(
    repo_id: str,
    *,
    models_dir: Path,
    registry: Registry,
    pattern: str | None = None,
    name_override: str | None = None,
    gpu_layers: int = 99,
    context_size: int = 8192,
    token: str | None = None,
) -> ModelEntry:
    """Download a GGUF (possibly sharded) from ``repo_id`` and register it.

    ``pattern`` is an fnmatch glob on filenames (e.g. ``*q5_k_m*``).
    ``token`` is passed through to huggingface-hub for gated repos.
    """
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=token)
    info = api.repo_info(repo_id=repo_id, repo_type="model")
    repo_files = [s.rfilename for s in (info.siblings or [])]
    groups = _group_files(repo_files)
    stem, files = _pick_gguf_group(groups, pattern)

    models_dir.mkdir(parents=True, exist_ok=True)
    log.info(
        "downloading %s / %s (%d file(s)) -> %s",
        repo_id,
        stem,
        len(files),
        models_dir,
    )

    local_paths: list[str] = []
    for f in files:
        p = hf_hub_download(
            repo_id=repo_id,
            filename=f,
            local_dir=str(models_dir),
            token=token,
        )
        local_paths.append(p)

    # For sharded downloads, register the first shard — llama.cpp auto-loads the rest.
    first = sorted(local_paths)[0]
    name = name_override or _slug(repo_id, Path(first).name)

    kind: ModelKind = "embed" if is_embedding_repo(f"{repo_id} {stem}") else "chat"
    if kind == "embed":
        entry = ModelEntry(
            name=name,
            gguf_path=Path(first),
            kind="embed",
            context_size=min(context_size, 8192),
            gpu_layers=gpu_layers,
            pooling="mean",
        )
    else:
        heur = guess_tool_format(f"{repo_id} {stem}")
        entry = ModelEntry(
            name=name,
            gguf_path=Path(first),
            kind="chat",
            context_size=context_size,
            gpu_layers=gpu_layers,
            supports_tools=bool(heur and heur.supports_tools),
            tool_format=heur.format if heur else None,
            chat_template=heur.chat_template if heur else None,
            defaults=SamplerDefaults(temperature=0.2, top_p=0.9),
        )
    return registry.upsert(entry)
