import hashlib
import json
import os
import re
import sqlite3
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests

from scanner import CodeChunk, RepoScanResult, scan_repository

DEFAULT_JINA_HF_MODEL = "jinaai/jina-embeddings-v2-base-code"
DEFAULT_JINA_OLLAMA_MODEL = "unclemusclez/jina-embeddings-v2-base-code"
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
CACHE_ROOT = Path(__file__).resolve().parent / "data"


def get_http_session() -> requests.Session:
    session = requests.Session()
    session.trust_env = False
    return session


@dataclass
class SearchHit:
    file_path: str
    abs_path: str
    start_line: int
    end_line: int
    content: str
    semantic_score: float
    hybrid_score: float


@dataclass
class IndexStats:
    repo_root: str
    db_path: str
    total_files: int
    indexed_files: int
    skipped_unchanged_files: int
    removed_files: int
    total_chunks: int
    new_chunks_embedded: int
    backend_used: str
    elapsed_seconds: float


def _resolve_writable_cache_dir() -> Path:
    candidates = [
        CACHE_ROOT,
        Path(tempfile.gettempdir()) / "local_rag_cache",
    ]
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return candidate
        except OSError:
            continue
    return Path(tempfile.gettempdir())


def get_repo_db_path(repo_path: str, custom_db_path: Optional[str] = None) -> Path:
    if custom_db_path:
        return Path(custom_db_path).resolve()
    root = Path(repo_path).resolve()
    short_hash = hashlib.sha256(str(root).lower().encode("utf-8")).hexdigest()[:10]
    safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", root.name) or "repo"
    cache_dir = _resolve_writable_cache_dir()
    return cache_dir / f"{safe_name}_{short_hash}.db"


class JinaCodeEmbedder:
    """
    Hybrid Jina Code Embedder supporting:
    1. PyTorch + Transformers (`jinaai/jina-embeddings-v2-base-code`) on CUDA FP16 / CPU
    2. Ollama `/api/embed` (`jina/jina-embeddings-v2-base-code`)
    Automatically releases VRAM after encoding so Stage 2 LLM has maximum headroom on 4GB GPUs.
    """

    def __init__(
        self,
        backend: str = "auto",
        hf_model: str = DEFAULT_JINA_HF_MODEL,
        ollama_model: str = DEFAULT_JINA_OLLAMA_MODEL,
        ollama_url: str = OLLAMA_BASE_URL,
        device: Optional[str] = None,
    ):
        self.backend = backend  # "auto", "torch", or "ollama"
        self.hf_model = hf_model
        self.ollama_model = ollama_model
        self.ollama_url = ollama_url.rstrip("/")
        self.device = device
        self._tokenizer = None
        self._model = None
        self.active_backend: Optional[str] = None

    def _is_ollama_model_available(self) -> bool:
        try:
            resp = get_http_session().get(f"{self.ollama_url}/api/tags", timeout=5)
            if resp.status_code != 200:
                return False
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            target_base = self.ollama_model.split(":")[0].lower()
            return any(target_base in m.lower() for m in models)
        except Exception:
            return False

    def _init_torch(self) -> None:
        import torch
        import transformers.pytorch_utils as _pt_utils
        from transformers import AutoModel, AutoTokenizer

        # Compatibility shim for transformers >= 5.0 with Jina v2 remote code (modeling_bert.py)
        if not hasattr(_pt_utils, "find_pruneable_heads_and_indices"):
            def _find_pruneable_heads_and_indices(heads, n_heads, head_size, already_pruned_heads):
                mask = torch.ones(n_heads, head_size)
                heads = set(heads) - already_pruned_heads
                for head in heads:
                    head = head - sum(1 if h < head else 0 for h in already_pruned_heads)
                    mask[head] = 0
                mask = mask.view(-1).contiguous().eq(1)
                index = torch.arange(len(mask))[mask].long()
                return heads, index
            _pt_utils.find_pruneable_heads_and_indices = _find_pruneable_heads_and_indices

        if not hasattr(_pt_utils, "prune_linear_layer"):
            def _prune_linear_layer(layer, index, dim=0):
                index = index.to(layer.weight.device)
                W = layer.weight.index_select(dim, index).clone().detach()
                if layer.bias is not None:
                    b = layer.bias.clone().detach() if dim == 1 else layer.bias[index].clone().detach()
                new_size = list(layer.weight.size())
                new_size[dim] = len(index)
                new_layer = torch.nn.Linear(new_size[1], new_size[0], bias=layer.bias is not None).to(layer.weight.device)
                new_layer.weight.requires_grad = False
                new_layer.weight.copy_(W.contiguous())
                new_layer.weight.requires_grad = True
                if layer.bias is not None:
                    new_layer.bias.requires_grad = False
                    new_layer.bias.copy_(b.contiguous())
                    new_layer.bias.requires_grad = True
                return new_layer
            _pt_utils.prune_linear_layer = _prune_linear_layer

        if not hasattr(_pt_utils, "apply_chunking_to_forward"):
            def _apply_chunking_to_forward(forward_fn, chunk_size, chunk_dim, *input_tensors):
                if chunk_size > 0:
                    num_chunks = input_tensors[0].shape[chunk_dim] // chunk_size
                    input_tensors_chunks = tuple(t.chunk(num_chunks, dim=chunk_dim) for t in input_tensors)
                    output_chunks = tuple(forward_fn(*chunk) for chunk in zip(*input_tensors_chunks))
                    return torch.cat(output_chunks, dim=chunk_dim)
                return forward_fn(*input_tensors)
            _pt_utils.apply_chunking_to_forward = _apply_chunking_to_forward

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.hf_model, trust_remote_code=True, local_files_only=True
        )
        try:
            self._model = AutoModel.from_pretrained(
                self.hf_model,
                trust_remote_code=True,
                dtype=dtype,
                local_files_only=True,
            )
        except TypeError:
            self._model = AutoModel.from_pretrained(
                self.hf_model,
                trust_remote_code=True,
                torch_dtype=dtype,
                local_files_only=True,
            )
        self._model.to(self.device)
        self._model.eval()
        self.active_backend = f"torch ({self.hf_model} on {self.device})"

    def _encode_lexical_hash(self, texts: List[str], dim: int = 768) -> np.ndarray:
        """Offline feature-hashing vector fallback when neither PyTorch model weights nor Ollama are offline/reachable."""
        vecs = np.zeros((len(texts), dim), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            tokens = re.findall(r"[a-zA-Z0-9_.-]{2,}", text.lower())
            if not tokens:
                continue
            for tok in tokens:
                h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
                idx = h % dim
                sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
                vecs[row_idx, idx] += sign
            norm = float(np.linalg.norm(vecs[row_idx]))
            if norm > 0:
                vecs[row_idx] /= norm
        return vecs

    def _ensure_ready(self) -> None:
        if self.active_backend is not None:
            return

        if self.backend == "ollama":
            self.active_backend = f"ollama ({self.ollama_model})"
            return

        if self.backend == "torch":
            self._init_torch()
            return

        # "auto": Prefer Ollama if jina model is already in Ollama (zero PyTorch memory overhead),
        # otherwise try PyTorch HF model, and fall back to Ollama or offline lexical hash if offline.
        if self._is_ollama_model_available():
            self.active_backend = f"ollama ({self.ollama_model})"
            return

        try:
            self._init_torch()
        except Exception:
            if self._is_ollama_model_available():
                self.active_backend = f"ollama ({self.ollama_model})"
            else:
                self.active_backend = "lexical-hash (offline fallback)"

    def _encode_torch(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        all_vecs: List[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=1024,
                    return_tensors="pt",
                ).to(self.device)

                outputs = self._model(**encoded)
                token_embeddings = outputs[0]
                attention_mask = encoded["attention_mask"]
                input_mask_expanded = (
                    attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
                )
                sum_embeddings = torch.sum(token_embeddings.float() * input_mask_expanded, 1)
                sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                pooled = sum_embeddings / sum_mask
                normalized = F.normalize(pooled, p=2, dim=1)
                all_vecs.append(normalized.cpu().numpy().astype(np.float32))

        return np.vstack(all_vecs) if all_vecs else np.zeros((0, 768), dtype=np.float32)

    def _encode_ollama(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        all_vecs: List[np.ndarray] = []
        session = get_http_session()
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = session.post(
                f"{self.ollama_url}/api/embed",
                json={"model": self.ollama_model, "input": batch, "keep_alive": "5s"},
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
            vecs = np.array(data["embeddings"], dtype=np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            vecs = vecs / norms
            all_vecs.append(vecs)
        return np.vstack(all_vecs) if all_vecs else np.zeros((0, 768), dtype=np.float32)

    def encode(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        if not texts:
            return np.zeros((0, 768), dtype=np.float32)
        self._ensure_ready()
        assert self.active_backend is not None
        if self.active_backend.startswith("ollama"):
            return self._encode_ollama(texts, batch_size=max(batch_size, 32))
        if self.active_backend.startswith("lexical-hash"):
            return self._encode_lexical_hash(texts)
        return self._encode_torch(texts, batch_size=batch_size)

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            del self._tokenizer
            self._model = None
            self._tokenizer = None
            self.active_backend = None
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS files (
            file_path TEXT PRIMARY KEY,
            abs_path TEXT NOT NULL,
            ext TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            line_count INTEGER NOT NULL,
            file_hash TEXT NOT NULL,
            is_entry_point INTEGER NOT NULL,
            updated_at REAL NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_path TEXT NOT NULL,
            abs_path TEXT NOT NULL,
            start_line INTEGER NOT NULL,
            end_line INTEGER NOT NULL,
            content TEXT NOT NULL,
            file_hash TEXT NOT NULL,
            embedding BLOB NOT NULL
        );
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_path);")
    conn.commit()


def format_chunk_for_embedding(chunk: CodeChunk) -> str:
    return f"File: {chunk.file_path} (lines {chunk.start_line}-{chunk.end_line})\n{chunk.content}"


def index_repository(
    repo_path: str,
    backend: str = "auto",
    force_reindex: bool = False,
    custom_db_path: Optional[str] = None,
    batch_size: int = 16,
) -> IndexStats:
    t0 = time.perf_counter()
    scan_result: RepoScanResult = scan_repository(repo_path)
    db_path = get_repo_db_path(scan_result.repo_root, custom_db_path)

    conn = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        init_db(conn)

        if force_reindex:
            conn.execute("DELETE FROM files;")
            conn.execute("DELETE FROM chunks;")
            conn.commit()

        existing_hashes: Dict[str, str] = dict(
            conn.execute("SELECT file_path, file_hash FROM files;").fetchall()
        )

        current_paths = {f.rel_path for f in scan_result.files}
        removed_paths = set(existing_hashes.keys()) - current_paths

        if removed_paths:
            conn.executemany(
                "DELETE FROM files WHERE file_path = ?;",
                [(p,) for p in removed_paths],
            )
            conn.executemany(
                "DELETE FROM chunks WHERE file_path = ?;",
                [(p,) for p in removed_paths],
            )
            conn.commit()

        changed_files = [
            f
            for f in scan_result.files
            if existing_hashes.get(f.rel_path) != f.file_hash
        ]
        unchanged_count = len(scan_result.files) - len(changed_files)
        changed_paths = {f.rel_path for f in changed_files}

        chunks_to_embed = [c for c in scan_result.chunks if c.file_path in changed_paths]
        embedder = JinaCodeEmbedder(backend=backend)
        backend_used = "cached (no changes)"

        if chunks_to_embed:
            texts = [format_chunk_for_embedding(c) for c in chunks_to_embed]
            vectors = embedder.encode(texts, batch_size=batch_size)
            backend_used = embedder.active_backend or backend

            if changed_paths:
                conn.executemany(
                    "DELETE FROM chunks WHERE file_path = ?;",
                    [(p,) for p in changed_paths],
                )

            now = time.time()
            conn.executemany(
                """
                INSERT OR REPLACE INTO files
                (file_path, abs_path, ext, size_bytes, line_count, file_hash, is_entry_point, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                [
                    (
                        f.rel_path,
                        f.abs_path,
                        f.ext,
                        f.size_bytes,
                        f.line_count,
                        f.file_hash,
                        1 if f.is_entry_point else 0,
                        now,
                    )
                    for f in changed_files
                ],
            )

            chunk_rows = [
                (
                    c.file_path,
                    c.abs_path,
                    c.start_line,
                    c.end_line,
                    c.content,
                    c.file_hash,
                    vectors[idx].tobytes(),
                )
                for idx, c in enumerate(chunks_to_embed)
            ]
            conn.executemany(
                """
                INSERT INTO chunks
                (file_path, abs_path, start_line, end_line, content, file_hash, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                chunk_rows,
            )

        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('repo_root', ?);",
            (scan_result.repo_root,),
        )
        conn.execute(
            "INSERT OR REPLACE INTO meta (key, value) VALUES ('last_indexed', ?);",
            (str(time.time()),),
        )
        if backend_used != "cached (no changes)":
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('backend', ?);",
                (backend_used,),
            )
        conn.commit()

        total_chunks_in_db = conn.execute("SELECT COUNT(*) FROM chunks;").fetchone()[0]
    finally:
        conn.close()
    embedder.unload()

    return IndexStats(
        repo_root=scan_result.repo_root,
        db_path=str(db_path),
        total_files=len(scan_result.files),
        indexed_files=len(changed_files),
        skipped_unchanged_files=unchanged_count,
        removed_files=len(removed_paths),
        total_chunks=total_chunks_in_db,
        new_chunks_embedded=len(chunks_to_embed),
        backend_used=backend_used,
        elapsed_seconds=round(time.perf_counter() - t0, 2),
    )


def compute_lexical_bonus(query: str, file_path: str, content: str) -> float:
    tokens = [
        t.lower()
        for t in re.findall(r"[a-zA-Z0-9_]{3,}", query)
        if t.lower() not in {"where", "what", "how", "the", "and", "for", "with", "from", "this", "that", "file", "code", "Handled", "handled", "does", "used"}
    ]
    if not tokens:
        return 0.0

    path_lower = file_path.lower()
    content_lower = content.lower()
    matched_path = sum(1 for t in tokens if t in path_lower)
    matched_content = sum(1 for t in tokens if t in content_lower)

    path_ratio = matched_path / len(tokens)
    content_ratio = matched_content / len(tokens)
    return min(0.15, (path_ratio * 0.08) + (content_ratio * 0.07))


def search_repository(
    repo_path: str,
    query: str,
    top_k: int = 5,
    backend: str = "auto",
    custom_db_path: Optional[str] = None,
    auto_index: bool = True,
    max_chunks_per_file: int = 2,
) -> List[SearchHit]:
    db_path = get_repo_db_path(repo_path, custom_db_path)
    if not db_path.exists() and auto_index:
        index_repository(repo_path, backend=backend, custom_db_path=custom_db_path)

    conn = sqlite3.connect(str(db_path))
    rows = conn.execute(
        "SELECT file_path, abs_path, start_line, end_line, content, embedding FROM chunks;"
    ).fetchall()
    conn.close()

    if not rows:
        if auto_index:
            index_repository(repo_path, backend=backend, custom_db_path=custom_db_path)
            conn = sqlite3.connect(str(db_path))
            rows = conn.execute(
                "SELECT file_path, abs_path, start_line, end_line, content, embedding FROM chunks;"
            ).fetchall()
            conn.close()
        if not rows:
            return []

    embedder = JinaCodeEmbedder(backend=backend)
    q_vec = embedder.encode([query])[0]
    embedder.unload()

    dim = q_vec.shape[0]
    valid_rows = []
    vec_list = []
    for row in rows:
        arr = np.frombuffer(row[5], dtype=np.float32)
        if arr.shape[0] == dim:
            valid_rows.append(row)
            vec_list.append(arr)

    if not vec_list:
        return []

    matrix = np.vstack(vec_list)
    semantic_scores = matrix @ q_vec

    scored_candidates: List[SearchHit] = []
    for idx, row in enumerate(valid_rows):
        file_path, abs_path, start_line, end_line, content, _ = row
        sem_score = float(semantic_scores[idx])
        lex_bonus = compute_lexical_bonus(query, file_path, content)
        scored_candidates.append(
            SearchHit(
                file_path=file_path,
                abs_path=abs_path,
                start_line=start_line,
                end_line=end_line,
                content=content,
                semantic_score=round(sem_score, 4),
                hybrid_score=round(sem_score + lex_bonus, 4),
            )
        )

    scored_candidates.sort(key=lambda h: h.hybrid_score, reverse=True)

    # Diversify results so one huge file doesn't monopolize all top-k slots
    selected: List[SearchHit] = []
    per_file_counts: Dict[str, int] = {}
    overflow: List[SearchHit] = []

    for hit in scored_candidates:
        count = per_file_counts.get(hit.file_path, 0)
        if count < max_chunks_per_file:
            selected.append(hit)
            per_file_counts[hit.file_path] = count + 1
            if len(selected) >= top_k:
                break
        else:
            overflow.append(hit)

    if len(selected) < top_k:
        for hit in overflow:
            selected.append(hit)
            if len(selected) >= top_k:
                break

    return selected
