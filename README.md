# Local RAG - Hybrid Codebase Explorer

A **100% local codebase indexing & summarization tool** tailored, that maps repositories and finds relevant code snippets without spending cloud AI tokens.

---

## Architecture (2-Stage Hybrid)

1. **Stage 1 — Semantic + Hybrid Code Search (`indexer.py`)**
   - **Model:** `jina-embeddings-v2-base-code` (runs via Ollama `unclemusclez/jina-embeddings-v2-base-code` or PyTorch CUDA FP16 `jinaai/jina-embeddings-v2-base-code`).
   - **Storage:** Incremental SQLite vector store (`C:\AI\Local RAG\.cache\<repo_name>_<hash>\index.db`) with SHA-256 file change detection. Only modified files are re-embedded on subsequent runs.
   - **Scoring:** Vectorized cosine similarity combined with a lexical identifier/path boost and per-file diversification.

2. **Stage 2 — Local Code Summarizer (`summarizer.py`)**
   - **Runtime:** Ollama (`http://localhost:11434`)
   - **Model:** `hf.co/unsloth/Qwen3.5-4B-GGUF:Q4_K_M` (~2.7 GB VRAM footprint, configured with `think: false` and `num_ctx: 4096` for fast, low-VRAM inference).
   - **Capabilities:**
     - Synthesize concise answers with exact file and line citations from Stage 1 search hits (`ask`).
     - Generate a comprehensive `PROJECT_MAP.md` summarizing repository architecture and entry points (`map`).

---

## CLI Usage

Run from `C:\AI\Local RAG`:

```powershell
# 1. Check GPU, PyTorch CUDA, and Ollama model status
python cli.py status

# 2. Index a repository (incremental — caches vectors in .cache/)
python cli.py index "C:\AI\Local RAG"

# 3. Stage 1 Only: Fast semantic + hybrid code search
python cli.py search "where are vector embeddings stored in SQLite?" --repo "C:\AI\Local RAG" --top-k 5

# 4. Stage 1 + Stage 2: Search code and summarize the answer with Qwen3.5-4B
python cli.py ask "how does incremental indexing and lexical scoring work?" --repo "C:\AI\Local RAG"

# 5. Generate PROJECT_MAP.md for a repository
python cli.py map --repo "C:\AI\Local RAG"

# 6. Verify index completeness against the files on disk (measured, not estimated)
python cli.py coverage "C:\AI\Local RAG"

# 7. Measure real retrieval accuracy against a labeled golden set
python cli.py eval "C:\AI\Local RAG" --verbose

# 8. Manage cached index databases
python cli.py cache list
python cli.py cache clean --repo "C:\AI\Local RAG"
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

`mcp_server.py` exposes a standard JSON-RPC 2.0 stdio MCP server with 7 tools:
- `local_rag_index` (also returns measured `coverage`)
- `local_rag_search`
- `local_rag_ask`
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
      "args": ["C:\\AI\\LocalRAG\\mcp_server.py"]
    }
  }
}
```
