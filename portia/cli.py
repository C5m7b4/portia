"""`portia` command-line entrypoint."""

from __future__ import annotations

import os

import typer

from portia.config import get_settings
from portia.registry import Registry

app = typer.Typer(no_args_is_help=True, add_completion=False, help="Portia CLI")
models_app = typer.Typer(help="Inspect the model registry.")
app.add_typer(models_app, name="models")


@app.command()
def serve(
    host: str | None = typer.Option(None, help="Override host."),
    port: int | None = typer.Option(None, help="Override port."),
    reload: bool = typer.Option(False, help="Enable uvicorn autoreload."),
) -> None:
    """Start the Portia HTTP server."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "portia.api.app:create_app",
        host=host or settings.host,
        port=port or settings.port,
        reload=reload,
        factory=True,
    )


@app.command()
def mcp() -> None:
    """Run Portia as an MCP server over stdio."""
    from portia.mcp_server import main as mcp_main

    mcp_main()


@models_app.command("list")
def models_list() -> None:
    """List registered models."""
    settings = get_settings()
    reg = Registry(settings.registry_path)
    for m in reg.list_models():
        tools = "tools" if m.supports_tools else "no-tools"
        exists = "ok" if m.gguf_path.exists() else "MISSING"
        typer.echo(
            f"{m.name}\t{tools}\tctx={m.context_size}\t"
            f"gpu_layers={m.gpu_layers}\t{exists}\t{m.gguf_path}"
        )


@models_app.command("remove")
def models_remove(name: str = typer.Argument(..., help="Model name to remove.")) -> None:
    """Remove a model entry from models.yaml."""
    settings = get_settings()
    reg = Registry(settings.registry_path)
    try:
        reg.remove(name)
    except KeyError:
        typer.secho(f"no such model: {name}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)
    typer.secho(f"removed '{name}'", fg=typer.colors.GREEN)


@models_app.command("prune")
def models_prune() -> None:
    """Remove registry entries whose gguf_path does not exist on disk."""
    settings = get_settings()
    reg = Registry(settings.registry_path)
    removed: list[str] = []
    for m in reg.list_models():
        if not m.gguf_path.exists():
            reg.remove(m.name)
            removed.append(m.name)
    if not removed:
        typer.echo("nothing to prune.")
        return
    typer.secho(f"pruned {len(removed)}: {', '.join(removed)}", fg=typer.colors.GREEN)


@app.command()
def pull(
    repo_id: str = typer.Argument(
        ..., help="Hugging Face repo ID, e.g. 'Qwen/Qwen2.5-0.5B-Instruct-GGUF'."
    ),
    pattern: str = typer.Option(
        None,
        "--pattern",
        "-p",
        help="fnmatch glob to pick a specific GGUF (e.g. '*q5_k_m*').",
    ),
    name: str = typer.Option(
        None, "--name", "-n", help="Override the registered model name."
    ),
    gpu_layers: int = typer.Option(99, help="Layers to offload to GPU."),
    context_size: int = typer.Option(8192, help="Context window."),
    token: str = typer.Option(
        None,
        "--token",
        envvar="HF_TOKEN",
        help="Hugging Face token (only needed for gated/private repos).",
    ),
    list_only: bool = typer.Option(
        False,
        "--list",
        help="List available GGUF shard groups in the repo without downloading.",
    ),
) -> None:
    """Download a GGUF from Hugging Face and auto-register it in models.yaml."""
    from portia.pull import list_ggufs, pull as do_pull

    settings = get_settings()
    if list_only:
        try:
            groups = list_ggufs(repo_id, token=token or os.environ.get("HF_TOKEN"))
        except Exception as e:  # noqa: BLE001
            typer.secho(f"listing failed: {e}", fg=typer.colors.RED, err=True)
            raise typer.Exit(1) from e
        if not groups:
            typer.echo("(no GGUF files in repo)")
            return
        for stem, files in sorted(groups.items()):
            typer.echo(f"{stem}\t({len(files)} file(s))")
            for f in files:
                typer.echo(f"    {f}")
        return

    reg = Registry(settings.registry_path)
    try:
        entry = do_pull(
            repo_id,
            models_dir=settings.models_dir,
            registry=reg,
            pattern=pattern,
            name_override=name,
            gpu_layers=gpu_layers,
            context_size=context_size,
            token=token or os.environ.get("HF_TOKEN"),
        )
    except Exception as e:  # noqa: BLE001
        typer.secho(f"pull failed: {e}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1) from e

    typer.secho(
        f"registered '{entry.name}' -> {entry.gguf_path}", fg=typer.colors.GREEN
    )
    if entry.supports_tools:
        typer.echo(f"  tool_format: {entry.tool_format} (auto-detected)")
    else:
        typer.echo(
            "  supports_tools=false (no heuristic match). "
            "Edit models.yaml to enable tool calling."
        )


if __name__ == "__main__":
    app()
