# Local RAG - Hybrid Codebase Explorer

A **100% local codebase indexing & summarization tool** that maps repositories and finds relevant code snippets without spending cloud AI tokens.

> **Portfolio Guideline**
> - *The Problem: AI coding assistants burn through cloud tokens and risk exposing private code when scanning entire repositories from scratch, while heavy local LLMs fail on entry-level laptops (4GB VRAM).*
> - *Real-World Scenario: Imagine onboarding onto an unfamiliar 200-file repo on a 4GB VRAM laptop and needing to fix a bug without burning cloud API credits. Instead of letting the AI read dozens of files, `LocalRAG` maps the repo into `PROJECT_MAP.md`, uses hybrid search (Jina Code Embeddings + SQLite FTS5 BM25 fused via RRF) to pinpoint the exact function and line range, and hands only those snippets to the coding agent via MCP (`local_rag_search` + `local_rag_read_range`).*
> - *Key Engineering Highlights: AST/brace-aware chunking, SHA-256 + `git diff` incremental auto-sync, hardware-aware VRAM handoff (`Qwen3.5-4B Q4_K_M`), optional PyO3 Rust accelerator (`1.52x` faster scan on 195 files / `~27%` faster cosine scoring), and measured retrieval evaluation (`100% Recall@3`, `0.9583 MRR` on a 12-case golden set).*

---

## Architecture (2-Stage Hybrid)

![LocalRAG Architecture](assets/architecture_figcraft.png)

1. **Stage 1 — Semantic + BM25 Hybrid Code Search (`scanner.py`, `indexer.py`)**
   - **Model:** `jina-embeddings-v2-base-code` (runs via Ollama `unclemusclez/jina-embeddings-v2-base-code`, PyTorch CUDA FP16 `jinaai/jina-embeddings-v2-base-code`, or offline lexical-hash fallback).
   - **Chunking:** AST-aware Python chunking (splits large classes per method as `ClassName.method_name`), comment/string-aware brace block chunking for JS/TS/Go/Rust/C-family, and non-truncating long-line splitting.
   - **Storage & Sync:** Incremental SQLite + FTS5 store (`data/<repo_name>_<hash>.db`) with SHA-256 change detection, git-fast incremental sync, and automatic sync on `search` (`auto_index=True`).
   - **Scoring:** Vectorized cosine similarity fused with SQLite FTS5 BM25 via Reciprocal Rank Fusion (RRF), lexical bonus, and per-file diversification. Module-level embedder caching avoids reload thrashing between consecutive queries and unloads VRAM before Stage 2 LLM calls.

2. **Stage 2 — Local Code Summarizer (`summarizer.py`)**
   - **Runtime:** Ollama (`http://127.0.0.1:11434`)
   - **Model:** `qwen3.5-4b-code:latest` / `hf.co/unsloth/Qwen3.5-4B-GGUF:Q4_K_M` (~2.7 GB VRAM footprint, configured with `think: false`, `num_ctx: 4096`, and context-budget guarding).
   - **Capabilities:**
     - Synthesize concise answers with exact file and line citations from Stage 1 search hits (`ask`), with distinct handling for offline vs timeout errors.
     - Generate a comprehensive `PROJECT_MAP.md` summarizing repository architecture and entry points (`map`).

---

## Quick Setup

```bash
git clone https://github.com/Dioscuri222/local-code-rag.git
cd local-code-rag
pip install -r requirements.txt

# Pull local embedding & summarizer models in Ollama
ollama pull unclemusclez/jina-embeddings-v2-base-code
ollama pull hf.co/unsloth/Qwen3.5-4B-GGUF:Q4_K_M
```

---

## CLI Usage

Run from `your-directory/LocalRAG`:

```bash
# 1. Check GPU, PyTorch CUDA, and Ollama model status
python cli.py status

# 2. Index a repository (incremental — caches vectors in data/)
python cli.py index "/path/to/your/repo"

# 3. Stage 1 Only: Fast semantic + hybrid code search
python cli.py search "where are vector embeddings stored in SQLite?" --repo "/path/to/your/repo" --top-k 5

# 4. Stage 1 + Stage 2: Search code and summarize the answer with Qwen3.5-4B
python cli.py ask "how does incremental indexing and lexical scoring work?" --repo "/path/to/your/repo"

# 5. Generate PROJECT_MAP.md for a repository
python cli.py map --repo "/path/to/your/repo"

# 6. Verify index completeness against the files on disk (measured, not estimated)
python cli.py coverage "/path/to/your/repo"

# 7. Measure real retrieval accuracy against a labeled golden set
python cli.py eval "/path/to/your/repo" --verbose

# 8. Manage cached index databases
python cli.py cache list
python cli.py cache clean --repo "/path/to/your/repo"
```

---

## Measuring accuracy (no estimates)

Two different questions, two different measurements:

**1. Coverage — "was everything actually read?"** (`coverage`, also printed after `index`)
Deterministic. The repo is re-scanned from disk and compared against the index. A file counts as *fully indexed* only if its SHA-256 matches **and** the stored chunk count equals what the scanner produces now.
`coverage % = fully indexed files / eligible files` — eligible = supported files that are not ignored (including ones that could not be read: too large, binary, read error). The report also lists stale/missing/incomplete files, chunks whose text was truncated, extensions that were skipped as unsupported, and whether the embedding backend fell back to the degraded `lexical-hash` mode.

**2. Retrieval accuracy — "does search find the right code?"** (`eval`)
Needs ground truth, so it runs a labeled golden set and reports **Recall@1/3/k** (with a 95% Wilson interval, because small sets are noisy) and **MRR**. If no golden set exists, it says `NO_EVAL_SET` — accuracy is *not measured*, never guessed.

Golden set format (`<repo>/.local_rag_eval.json`, or `evals/<repo_name>.json` next to this tool):

```json
{
  "cases": [
    {"id": "jwt", "query": "where is the JWT verified", "expected": [{"file": "src/middleware/auth.js"}]},
    {"id": "db",  "query": "database connection pool", "expected": [{"file": "src/db.js", "lines": [1, 20]}]}
  ]
}
```

A hit is correct when a returned chunk is in an expected file (and overlaps `lines`, if given). Write labels from the source, not from search output, and keep a mix of easy and hard queries — a golden set of only lexically obvious queries will score 100% and tell you little. Results are valid for that golden set only. The `evals/` folder and `.local_rag_eval.json` are never indexed, so labels cannot leak into search.

---

## Optional MCP Server Integration for your AI Agent (`mcp_server.py`)

`mcp_server.py` exposes a standard JSON-RPC 2.0 stdio MCP server with 8 tools:
- `local_rag_index` (also returns measured `coverage`)
- `local_rag_search` *(preferred for coding agents)*
- `local_rag_read_range` *(read exact line ranges around search hits without loading whole files)*
- `local_rag_ask` *(best for human CLI/Q&A)*
- `local_rag_map`
- `local_rag_coverage`
- `local_rag_eval`
- `local_rag_cache`

Example MCP config entry:
```json
{
  "mcpServers": {
    "local-rag": {
      "command": "python",
      "args": ["/path/to/your-directory/LocalRAG/mcp_server.py"]
    }
  }
}
```

---

## Optional Rust Hybrid Accelerator (`rust_core/`)

`local_rag_core` is an optional `PyO3` + `rayon` + `sha2` extension ([PLAN_RUST_HYBRID.md](PLAN_RUST_HYBRID.md)) that accelerates parallel file reading/SHA-256 hashing (`read_and_hash_files`) and raw SQLite BLOB dot-product scoring (`cosine_scores`), with automatic pure-Python/NumPy fallback when not compiled.

- **Measured Benchmarks:**
  - `scan_repository` on `OpenAmika` (195 files, 4,849 chunks, best of 3 warm runs): **527.1 ms (Rust)** vs **799.7 ms (Python)** (**1.52x / +34.1% faster**, 100% hash & chunk parity).
  - `cosine_scores` on 5,000 × 768-d vectors: **9.2 ms (Rust)** vs **12.6 ms (NumPy)** (**~27% faster**, `max_diff = 1.27e-07`).

```powershell
# Optional build (requires Rust toolchain + MSVC C++ Build Tools + maturin)
python -m maturin build --release --manifest-path rust_core/Cargo.toml -i python
pip install --force-reinstall --no-deps rust_core/target/wheels/local_rag_core-*.whl
```
