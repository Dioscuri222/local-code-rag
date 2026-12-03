"""Measured retrieval accuracy for Local RAG.

Runs a labeled golden set (queries + the file/lines that truly answer them) through
`search_repository` and reports Recall@k and MRR. Nothing here is estimated: every number
is computed from the ranked results the search engine actually returned.
"""

import json
import math
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from indexer import (
    get_repo_db_path,
    index_repository,
    search_repository,
)

EVAL_DIR = Path(__file__).resolve().parent / "evals"
REPO_EVAL_FILENAME = ".local_rag_eval.json"


def find_eval_file(repo_path: str) -> Optional[Path]:
    """Lookup order: <repo>/.local_rag_eval.json, then evals/<repo_name>.json next to this tool."""
    root = Path(repo_path).resolve()
    candidates = [
        root / REPO_EVAL_FILENAME,
        EVAL_DIR / f"{re.sub(r'[^a-zA-Z0-9_-]', '_', root.name)}.json",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _norm(path: str) -> str:
    return path.replace("\\", "/").strip("/").lower()


def _hit_matches(hit_path: str, hit_start: int, hit_end: int, expected: Dict[str, Any]) -> bool:
    exp_file = _norm(expected["file"])
    hp = _norm(hit_path)
    if not (hp == exp_file or hp.endswith("/" + exp_file)):
        return False
    lines = expected.get("lines")
    if lines:
        exp_start, exp_end = int(lines[0]), int(lines[1])
        return hit_start <= exp_end and exp_start <= hit_end
    return True


def _wilson_interval(successes: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson score interval, as percentages. Shows how much to trust a small golden set."""
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return round(100 * max(0.0, center - margin), 1), round(100 * min(1.0, center + margin), 1)


def _indexed_files(repo_path: str) -> set:
    db_path = get_repo_db_path(repo_path)
    if not db_path.exists():
        return set()
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    try:
        return {_norm(r[0]) for r in conn.execute("SELECT file_path FROM files;").fetchall()}
    except sqlite3.Error:
        return set()
    finally:
        conn.close()


def load_eval_cases(eval_path: Path) -> List[Dict[str, Any]]:
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    cases = data["cases"] if isinstance(data, dict) else data
    if not cases:
        raise ValueError(f"No cases found in {eval_path}")
    for i, case in enumerate(cases, 1):
        if not case.get("query") or not case.get("expected"):
            raise ValueError(f"Case #{i} in {eval_path} needs 'query' and a non-empty 'expected' list.")
        for exp in case["expected"]:
            if "file" not in exp:
                raise ValueError(f"Case #{i}: every expected entry needs a 'file'.")
    return cases


def evaluate_repository(
    repo_path: str,
    eval_file: Optional[str] = None,
    top_k: int = 5,
    backend: str = "auto",
) -> Dict[str, Any]:
    root = Path(repo_path).resolve()
    path = Path(eval_file).resolve() if eval_file else find_eval_file(str(root))
    if path is None or not path.is_file():
        return {
            "status": "NO_EVAL_SET",
            "message": (
                f"No golden set found. Create '{root / REPO_EVAL_FILENAME}' or "
                f"'{EVAL_DIR / (re.sub(r'[^a-zA-Z0-9_-]', '_', root.name) + '.json')}' "
                "(see README: Measuring accuracy). Retrieval accuracy is NOT measured."
            ),
        }

    cases = load_eval_cases(path)
    # Make sure we evaluate the current state of the repo (incremental, cheap when unchanged).
    index_stats = index_repository(str(root), backend=backend)
    indexed = _indexed_files(str(root))

    ks = sorted({1, min(3, top_k), top_k})
    results: List[Dict[str, Any]] = []
    unknown_label_files: List[str] = []

    for idx, case in enumerate(cases, 1):
        expected = case["expected"]
        for exp in expected:
            if _norm(exp["file"]) not in indexed and not any(
                p.endswith("/" + _norm(exp["file"])) for p in indexed
            ):
                unknown_label_files.append(exp["file"])

        hits = search_repository(
            str(root), query=case["query"], top_k=top_k, backend=backend, auto_index=False
        )
        rank: Optional[int] = None
        for pos, hit in enumerate(hits, 1):
            if any(_hit_matches(hit.file_path, hit.start_line, hit.end_line, e) for e in expected):
                rank = pos
                break

        results.append(
            {
                "id": case.get("id", f"q{idx}"),
                "query": case["query"],
                "rank": rank,
                "top_hits": [f"{h.file_path}:{h.start_line}-{h.end_line}" for h in hits[:3]],
                "expected": [
                    e["file"] + (f":{e['lines'][0]}-{e['lines'][1]}" if e.get("lines") else "")
                    for e in expected
                ],
            }
        )

    n = len(results)
    recall: Dict[str, Any] = {}
    for k in ks:
        ok = sum(1 for r in results if r["rank"] is not None and r["rank"] <= k)
        lo, hi = _wilson_interval(ok, n)
        recall[f"recall@{k}"] = {
            "correct": ok,
            "total": n,
            "pct": round(100.0 * ok / n, 1),
            "ci95_pct": [lo, hi],
        }
    mrr = round(sum(1.0 / r["rank"] for r in results if r["rank"]) / n, 4)

    return {
        "status": "MEASURED",
        "repo_root": str(root),
        "eval_file": str(path),
        "cases": n,
        "top_k": top_k,
        "mrr": mrr,
        "metrics": recall,
        "misses": [r for r in results if r["rank"] is None],
        "results": results,
        "unknown_label_files": sorted(set(unknown_label_files)),
        "index_sync_mode": index_stats.sync_mode,
        "backend": index_stats.backend_used,
        "note": (
            "A hit is correct when a returned chunk is in an expected file "
            "(and overlaps the expected lines, when given). Valid for this golden set only."
        ),
    }
