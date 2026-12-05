import tempfile
import unittest
import zipfile
from pathlib import Path

from multimodal import (
    extract_markdown_multimodal_chunks,
    resolve_safe_repo_path,
    validate_binary_file,
    validate_zip_archive,
)


class TestMultimodalSecurityAndMarkdown(unittest.TestCase):
    def test_validate_binary_file_size_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "big.bin"
            p.write_bytes(b"a" * 2048)
            validate_binary_file(p, max_bytes=4096)
            with self.assertRaises(ValueError):
                validate_binary_file(p, max_bytes=1024)

    def test_validate_zip_archive_rejects_zip_bomb_and_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            bomb = Path(tmp) / "bomb.docx"
            with zipfile.ZipFile(bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("word/document.xml", "A" * (500 * 1024))
            # Uncompressed 500KB with strict 100KB limit must fail
            with self.assertRaises(ValueError):
                validate_zip_archive(bomb, max_uncompressed_bytes=100 * 1024)

            # High compression ratio check
            with self.assertRaises(ValueError):
                validate_zip_archive(bomb, max_uncompressed_bytes=10 * 1024 * 1024, max_ratio=5.0)

            # Path traversal entry inside zip
            evil = Path(tmp) / "evil.docx"
            with zipfile.ZipFile(evil, "w") as zf:
                zf.writestr("../escape.txt", "pwn")
            with self.assertRaises(ValueError):
                validate_zip_archive(evil)

            # Valid small zip passes
            ok = Path(tmp) / "ok.docx"
            with zipfile.ZipFile(ok, "w") as zf:
                zf.writestr("word/document.xml", "<w:document/>")
            validate_zip_archive(ok)

    def test_resolve_safe_repo_path_blocks_traversal_and_urls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            docs = root / "docs"
            imgs = docs / "img"
            imgs.mkdir(parents=True)
            inside = imgs / "arch.png"
            inside.write_bytes(b"png")
            outside = Path(tmp) / "secret.png"
            outside.write_bytes(b"secret")
            md_file = docs / "guide.md"
            md_file.write_text("", encoding="utf-8")

            self.assertEqual(resolve_safe_repo_path(root, md_file, "img/arch.png"), inside.resolve())
            self.assertIsNone(resolve_safe_repo_path(root, md_file, "../../secret.png"))
            self.assertIsNone(resolve_safe_repo_path(root, md_file, str(outside)))
            self.assertIsNone(resolve_safe_repo_path(root, md_file, "https://example.com/a.png"))

    def test_extract_markdown_tables_equations_and_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "chart.png"
            img.write_bytes(b"fake")
            md_path = root / "notes.md"
            md_text = (
                "# Performance\n\n"
                "Latency summary:\n\n"
                "| Stage | Time |\n"
                "| --- | --- |\n"
                "| Scan | 12ms |\n"
                "| Search | 9ms |\n\n"
                "Loss formula:\n"
                "$$\n"
                "L = \\frac{1}{N} \\sum_{i=1}^{N} (y_i - \\hat{y}_i)^2\n"
                "$$\n\n"
                "See diagram ![Latency Chart](chart.png) and ignore ![Bad](../outside.png).\n"
            )
            md_path.write_text(md_text, encoding="utf-8")

            chunks, img_refs = extract_markdown_multimodal_chunks(
                md_text, "notes.md", str(md_path), "hash1", root
            )
            tables = [c for c in chunks if c.modality == "table"]
            equations = [c for c in chunks if c.modality == "equation"]

            self.assertEqual(len(tables), 1)
            self.assertIn("| Scan | 12ms |", tables[0].content)
            self.assertEqual(tables[0].start_line, 5)
            self.assertEqual(tables[0].end_line, 8)

            self.assertEqual(len(equations), 1)
            self.assertIn("\\frac{1}{N}", equations[0].content)
            self.assertEqual(equations[0].start_line, 11)
            self.assertEqual(equations[0].end_line, 13)

            self.assertEqual(len(img_refs), 1)
            self.assertEqual(img_refs[0]["alt"], "Latency Chart")
            self.assertEqual(img_refs[0]["image_path"], img.resolve())
            self.assertIn("See diagram", img_refs[0]["context"])


if __name__ == "__main__":
    unittest.main()
