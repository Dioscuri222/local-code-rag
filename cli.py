from pathlib import Path
from typing import Optional

import requests
import typer
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from indexer import (
    DEFAULT_JINA_HF_MODEL,
    DEFAULT_JINA_OLLAMA_MODEL,
    OLLAMA_BASE_URL,
    clean_caches,
    get_http_session,
    index_repository,
    list_caches,
    search_repository,
)
from summarizer import (
    DEFAULT_OLLAMA_LLM,
    generate_project_map,
    resolve_ollama_model,
    summarize_search_hits,
)

app = typer.Typer(
    name="local-rag",
    help="Local RAG — 100% Local Hybrid Codebase Explorer (Jina Embeddings + Qwen3.5-4B on Ollama)",
    add_completion=False,
)
cache_app = typer.Typer(help="Manage local SQLite RAG index caches.")
app.add_typer(cache_app, name="cache")
console = Console()


@app.command("status")
def status_cmd(
    ollama_url: str = typer.Option(OLLAMA_BASE_URL, "--ollama-url", help="Ollama server URL"),
) -> None:
    """Check GPU/VRAM status, PyTorch CUDA availability, and Ollama models."""
    table = Table(title="Local RAG Environment Status", show_header=True)
    table.add_column("Component", style="cyan", no_wrap=True)
    table.add_column("Status", style="green")
    table.add_column("Details", style="white")

    # 1. Check PyTorch + CUDA
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            table.add_row(
                "PyTorch CUDA",
                "Available",
                f"{gpu_name} ({vram_gb:.1f} GB VRAM) | torch {torch.__version__}",
            )
        else:
            table.add_row("PyTorch CUDA", "CPU Only", f"torch {torch.__version__}")
    except Exception as e:
        table.add_row("PyTorch CUDA", "Error", str(e))

    # 2. Check Ollama server & models
    try:
        resp = get_http_session().get(f"{ollama_url.rstrip('/')}/api/tags", timeout=5)
        if resp.status_code == 200:
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            models_str = ", ".join(models) if models else "(no models pulled yet)"
            table.add_row("Ollama Daemon", "Running", f"{ollama_url} | Models: {models_str}")
        else:
            table.add_row("Ollama Daemon", f"HTTP {resp.status_code}", ollama_url)
    except Exception as e:
        table.add_row("Ollama Daemon", "Unreachable", str(e))

    table.add_row(
        "Stage 1 Embedder",
        "Configured",
        f"HF: {DEFAULT_JINA_HF_MODEL} | Ollama: {DEFAULT_JINA_OLLAMA_MODEL}",
    )
    table.add_row(
        "Stage 2 Summarizer",
        "Configured",
        f"Resolved Model: {resolve_ollama_model(DEFAULT_OLLAMA_LLM, ollama_url)}",
    )
    console.print(table)


@app.command("index")
def index_cmd(
    repo: str = typer.Argument(".", help="Path to the repository to scan and index"),
    backend: str = typer.Option(
        "auto",
        "--backend",
        "-b",
        help="Embedding backend: 'auto', 'torch', or 'ollama'",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Force full re-embedding of all files ignoring incremental cache",
    ),
) -> None:
    """Scan repository files, chunk code, and build/update the local Jina vector index."""
    repo_root = str(Path(repo).resolve())
    console.print(f"[bold cyan]Indexing repository:[/bold cyan] {repo_root} (backend={backend})")
    stats = index_repository(repo_root, backend=backend, force_reindex=force)

    table = Table(title="Indexing Summary", show_header=False)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold white")
    table.add_row("Repository Root", stats.repo_root)
    table.add_row("Index Database", stats.db_path)
    table.add_row("Sync Mode", stats.sync_mode)
    table.add_row("Embedder Backend", stats.backend_used)
    table.add_row("Total Code Files", str(stats.total_files))
    table.add_row("Updated / New Files", str(stats.indexed_files))
    table.add_row("Unchanged Cached Files", str(stats.skipped_unchanged_files))
    table.add_row("Removed Stale Files", str(stats.removed_files))
    table.add_row("Total Indexed Chunks", str(stats.total_chunks))
    table.add_row("New Chunks Embedded", str(stats.new_chunks_embedded))
    table.add_row("Elapsed Time", f"{stats.elapsed_seconds:.2f}s")
    console.print(table)


@app.command("search")
def search_cmd(
    query: str = typer.Argument(..., help="Semantic or hybrid code search query"),
    repo: str = typer.Option(".", "--repo", "-r", help="Target repository path"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of top code chunks to return"),
    backend: str = typer.Option("auto", "--backend", "-b", help="Embedding backend"),
) -> None:
    """Stage 1 Only: Fast semantic + hybrid code search returning ranked files and code chunks."""
    repo_root = str(Path(repo).resolve())
    hits = search_repository(repo_root, query=query, top_k=top_k, backend=backend)

    if not hits:
        console.print("[yellow]No matching code chunks found.[/yellow]")
        raise typer.Exit()

    console.print(
        f"\n[bold green]Top {len(hits)} matches for:[/bold green] [italic]\"{query}\"[/italic] in `{repo_root}`\n"
    )
    for idx, hit in enumerate(hits, 1):
        ext = Path(hit.file_path).suffix.lstrip(".") or "text"
        sym_part = f" [{hit.symbol}]" if hit.symbol else ""
        header = (
            f"#{idx} {hit.file_path}:{hit.start_line}-{hit.end_line}{sym_part} "
            f"(hybrid={hit.hybrid_score:.4f}, semantic={hit.semantic_score:.4f})"
        )
        syntax = Syntax(
            hit.content,
            ext,
            theme="monokai",
            line_numbers=True,
            start_line=hit.start_line,
            word_wrap=True,
        )
        console.print(Panel(syntax, title=header, border_style="cyan"))


@app.command("ask")
def ask_cmd(
    query: str = typer.Argument(..., help="Question about the codebase"),
    repo: str = typer.Option(".", "--repo", "-r", help="Target repository path"),
    top_k: int = typer.Option(5, "--top-k", "-k", help="Number of chunks to feed to the summarizer"),
    backend: str = typer.Option("auto", "--backend", "-b", help="Embedding backend"),
    model: str = typer.Option(DEFAULT_OLLAMA_LLM, "--model", "-m", help="Ollama LLM tag"),
    show_chunks: bool = typer.Option(False, "--show-chunks", help="Also print raw retrieved chunks"),
) -> None:
    """Stage 1 (Jina RAG) + Stage 2 (Qwen3.5-4B via Ollama): Retrieve relevant code and summarize the answer."""
    repo_root = str(Path(repo).resolve())
    console.print(f"[cyan]Stage 1:[/cyan] Searching `{repo_root}` with Jina embeddings...")
    hits = search_repository(repo_root, query=query, top_k=top_k, backend=backend)

    if not hits:
        console.print("[yellow]No matching code chunks found.[/yellow]")
        raise typer.Exit()

    console.print("[cyan]Retrieved Files:[/cyan]")
    for idx, h in enumerate(hits, 1):
        console.print(
            f"  {idx}. [bold]{h.file_path}[/bold] (lines {h.start_line}-{h.end_line}, score={h.hybrid_score:.4f})"
        )

    if show_chunks:
        for h in hits:
            console.print(Panel(h.content, title=f"{h.file_path}:{h.start_line}-{h.end_line}"))

    console.print(f"\n[cyan]Stage 2:[/cyan] Summarizing with local Ollama LLM (`{resolve_ollama_model(model)}`)...\n")
    answer = summarize_search_hits(query=query, hits=hits, model=model)
    console.print(Panel(answer, title=f"Answer: {query}", border_style="green"))


@app.command("map")
def map_cmd(
    repo: str = typer.Option(".", "--repo", "-r", help="Target repository path"),
    output: Optional[str] = typer.Option(
        None,
        "--output",
        "-o",
        help="Output Markdown file path (defaults to <repo>/PROJECT_MAP.md)",
    ),
    model: str = typer.Option(DEFAULT_OLLAMA_LLM, "--model", "-m", help="Ollama LLM tag"),
) -> None:
    """Generate a compact PROJECT_MAP.md summarizing repository structure and entry points via Ollama."""
    repo_root = Path(repo).resolve()
    out_path = Path(output).resolve() if output else (repo_root / "PROJECT_MAP.md")

    console.print(
        f"[cyan]Generating Project Map for[/cyan] `{repo_root}` -> `{out_path}` using `{resolve_ollama_model(model)}`..."
    )
    md_content = generate_project_map(
        repo_path=str(repo_root),
        output_path=str(out_path),
        model=model,
    )
    console.print(Panel(md_content, title=f"Generated {out_path.name}", border_style="green"))


@cache_app.command("list")
def cache_list_cmd() -> None:
    """List all cached SQLite RAG index databases."""
    items = list_caches()
    if not items:
        console.print("[yellow]No cached index databases found.[/yellow]")
        return

    table = Table(title="Local RAG Index Caches", show_header=True)
    table.add_column("Database", style="cyan", no_wrap=True)
    table.add_column("Schema", style="magenta", justify="center")
    table.add_column("Files", justify="right")
    table.add_column("Chunks", justify="right")
    table.add_column("Size", style="green", justify="right")
    table.add_column("Repository Root", style="white")

    for item in items:
        table.add_row(
            item["db_name"],
            f"v{item['schema_version']}",
            str(item["file_count"]),
            str(item["chunk_count"]),
            item["size_human"],
            item["repo_root"],
        )
    console.print(table)


@cache_app.command("clean")
def cache_clean_cmd(
    repo: Optional[str] = typer.Option(None, "--repo", "-r", help="Delete cache for a specific repository"),
    all_caches: bool = typer.Option(False, "--all", help="Delete all cached index databases"),
) -> None:
    """Delete one or all cached SQLite index databases."""
    if not repo and not all_caches:
        console.print("[red]Specify --repo <path> or --all.[/red]")
        raise typer.Exit(code=1)

    res = clean_caches(repo_path=repo, clean_all=all_caches)
    console.print(
        f"[green]Deleted {res['deleted_count']} cache(s), freed {res['freed_human']}.[/green]"
    )


if __name__ == "__main__":
    app()
