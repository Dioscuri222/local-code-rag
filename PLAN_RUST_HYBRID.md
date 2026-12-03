# Planning: Hybrid Python + Rust Accelerator (`local_rag_core`)

> **Status:** Planning Only (Belum Diimplementasikan)
> **Prinsip:** *The lazy way, but powerful* — pertahankan Python untuk orkestrasi (CLI, MCP, SQLite, Ollama, eval), dan pindahkan **hanya hot-path CPU** ke ekstensi Rust (`PyO3` + `maturin`) dengan fallback Python otomatis.

---

## 1. Prasyarat Environment (Saat Ini Belum Terpasang)

Hasil cek lokal menunjukkan `rustc` dan `cargo` belum terpasang di mesin ini. Sebelum implementasi:
1. Install **Rust toolchain** via `rustup` (Windows MSVC Build Tools).
2. Install **`maturin`**: `pip install maturin`.

---

## 2. Pembagian Tanggung Jawab (Python vs Rust)

| Komponen | Tetap di Python | Pindah ke Rust (`local_rag_core`) | Alasan |
|---|---|---|---|
| **Repo file walk + `.gitignore` + SHA-256** | Fallback jika wheel belum di-build | `ignore` + `rayon` + `sha2` | 5x–20x lebih cepat pada repo besar (>5.000 file) tanpa GIL. |
| **Cosine similarity + top-k scoring** | Fallback `numpy` | SIMD/tight `f32` dot-product | Menghindari overhead konversi & lebih hemat RAM untuk puluhan ribu chunk. |
| **Python AST & SQLite FTS5** | `ast`, `sqlite3` | Tidak dipindah dulu | Sudah cepat di Python; memindah SQLite ke Rust menambah duplikasi schema. |
| **Ollama HTTP, Summarizer, CLI, MCP** | `indexer.py`, `summarizer.py`, `cli.py`, `mcp_server.py` | Tidak dipindah | Bottleneck ada di inferensi GPU/CPU Ollama (85%–95% waktu), bukan Python. |

---

## 3. Struktur Crate Minimal

```text
C:\AI\LocalRAG\
├── rust_core\
│   ├── Cargo.toml        # pyo3, ignore, rayon, sha2
│   └── src\lib.rs        # 2 fungsi saja: scan_files_fast(), cosine_topk()
├── scanner.py            # try: import local_rag_core ... except ImportError: fallback Python
└── indexer.py            # gunakan cosine_topk() jika tersedia, else numpy
```

**Desain Fallback Wajib:** Jika `local_rag_core` belum di-compile (misal dijalankan di mesin lain tanpa Rust), `LocalRAG` tetap berjalan 100% normal menggunakan implementasi Python yang ada.

---

## 4. Rencana Audit & Benchmark (Sebelum vs Sesudah)

1. **Parity Test (Wajib 100% sama):**
   - Daftar file eligible, SHA-256 hash, dan urutan hasil `top_k` dari `local_rag_core` harus cocok persis dengan versi Python.
   - `local_rag_coverage` tetap `100.0%` (`truncated_chunks = 0`) dan `local_rag_eval` (`evals/LocalRAG.json`) tetap `MRR >= 0.9583`, `Recall@3 = 100%`.
2. **Benchmark Nyata (Repo Kecil vs Repo Besar):**
   - Ukur waktu `scan_repository()` dan `cosine_topk()` pada `C:\AI\LocalRAG` (~10 file) dan 1 repo besar (>1.000 file / monorepo) — catat *speedup* nyata dan konsumsi peak RAM.
3. **Go / No-Go Rule:**
   - Jika *speedup* end-to-end pada repo harian (<500 file) di bawah 20%, simpan crate sebagai akselerator opsional tanpa menjadikannya dependency wajib di `requirements.txt`.
