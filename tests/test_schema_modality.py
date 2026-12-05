import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from indexer import (
    SCHEMA_VERSION,
    SearchHit,
    _insert_chunks_and_fts,
    _needs_schema_migration,
    _reset_schema_for_migration,
    format_chunk_for_embedding,
    index_repository,
    init_db,
    search_repository,
)
from scanner import CodeChunk


class TestSchemaModality(unittest.TestCase):
    def test_codechunk_and_searchhit_defaults(self):
        chunk = CodeChunk(
            file_path="app.py",
            abs_path="/repo/app.py",
            start_line=1,
            end_line=5,
            content="x = 1",
            file_hash="abc",
        )
        self.assertEqual(chunk.modality, "code")
        self.assertIsNone(chunk.page)

        hit = SearchHit(
            file_path="doc.pdf",
            abs_path="/repo/doc.pdf",
            start_line=1,
            end_line=3,
            content="revenue table",
            semantic_score=0.8,
            hybrid_score=0.85,
            modality="table",
            page=4,
        )
        self.assertEqual(hit.modality, "table")
        self.assertEqual(hit.page, 4)

    def test_schema_v3_columns_and_migration_from_v2(self):
        self.assertEqual(SCHEMA_VERSION, "3")
        conn = sqlite3.connect(":memory:")
        try:
            # Simulate a v2 DB (no modality/page columns)
            conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);")
            conn.execute("INSERT INTO meta (key, value) VALUES ('schema_version', '2');")
            conn.execute(
                """
                CREATE TABLE chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_path TEXT NOT NULL,
                    abs_path TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    symbol TEXT NOT NULL DEFAULT '',
                    content TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    embedding BLOB NOT NULL
                );
                """
            )
            conn.execute(
                "CREATE VIRTUAL TABLE chunks_fts USING fts5(chunk_id UNINDEXED, file_path, symbol, content);"
            )
            conn.commit()

            self.assertTrue(_needs_schema_migration(conn))

            _reset_schema_for_migration(conn)
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?);",
                (SCHEMA_VERSION,),
            )
            conn.commit()

            cols = {r[1] for r in conn.execute("PRAGMA table_info(chunks);").fetchall()}
            self.assertIn("modality", cols)
            self.assertIn("page", cols)
            self.assertFalse(_needs_schema_migration(conn))
        finally:
            conn.close()

    def test_insert_and_format_multimodal_chunk(self):
        chunk = CodeChunk(
            file_path="report.pdf",
            abs_path="/repo/report.pdf",
            start_line=1,
            end_line=4,
            content="| Q1 | 120 |",
            file_hash="h1",
            symbol="page_2_table_1",
            modality="table",
            page=2,
        )
        formatted = format_chunk_for_embedding(chunk)
        self.assertIn("table", formatted)
        self.assertIn("page 2", formatted)

        conn = sqlite3.connect(":memory:")
        try:
            init_db(conn)
            vec = np.ones((1, 4), dtype=np.float32)
            _insert_chunks_and_fts(conn, [chunk], vec)
            row = conn.execute("SELECT modality, page FROM chunks;").fetchone()
            self.assertEqual(row, ("table", 2))
        finally:
            conn.close()

    def test_search_repository_returns_and_filters_modality(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            repo.mkdir()
            (repo / "main.py").write_text("def calculate_tax(amount):\n    return amount * 0.1\n", encoding="utf-8")
            db_path = Path(tmp) / "test.db"

            index_repository(str(repo), backend="hash", custom_db_path=str(db_path))

            # Insert a synthetic table chunk alongside code chunk
            conn = sqlite3.connect(str(db_path))
            try:
                sample_blob = conn.execute("SELECT embedding FROM chunks LIMIT 1;").fetchone()[0]
                vec = np.frombuffer(sample_blob, dtype=np.float32).reshape(1, -1)
                table_chunk = CodeChunk(
                    file_path="report.pdf",
                    abs_path=str(repo / "report.pdf"),
                    start_line=1,
                    end_line=2,
                    content="calculate_tax | rate | 10%",
                    file_hash="pdfhash",
                    symbol="tax_table",
                    modality="table",
                    page=3,
                )
                _insert_chunks_and_fts(conn, [table_chunk], vec)
                conn.commit()
            finally:
                conn.close()

            table_hits = search_repository(
                str(repo),
                "calculate_tax",
                top_k=5,
                backend="hash",
                custom_db_path=str(db_path),
                auto_index=False,
                modality="table",
            )
            self.assertEqual(len(table_hits), 1)
            self.assertEqual(table_hits[0].modality, "table")
            self.assertEqual(table_hits[0].page, 3)

            code_hits = search_repository(
                str(repo),
                "calculate_tax",
                top_k=5,
                backend="hash",
                custom_db_path=str(db_path),
                auto_index=False,
                modality="code",
            )
            self.assertGreaterEqual(len(code_hits), 1)
            self.assertTrue(all(h.modality == "code" for h in code_hits))


if __name__ == "__main__":
    unittest.main()
