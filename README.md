# Local RAG — Hybrid Codebase Explorer

A **100% local codebase indexing & summarization tool** tailored for **NVIDIA GeForce RTX 2050 Laptop (4GB VRAM)** that maps repositories and finds relevant code snippets without spending cloud AI tokens.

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
```

---

## Optional MCP Server Integration (`mcp_server.py`)

`mcp_server.py` exposes a standard JSON-RPC 2.0 stdio MCP server with 4 tools:
- `local_rag_index`
- `local_rag_search`
- `local_rag_ask`
- `local_rag_map`

Example MCP config entry:
```json
{
  "mcpServers": {
    "local-rag": {
      "command": "python",
      "args": ["C:\\AI\\Local RAG\\mcp_server.py"]
    }
  }
}
```
