import io
import tempfile
import unittest
from pathlib import Path

import pymupdf as fitz
from PIL import Image

from multimodal import parse_pdf_file


class TestMultimodalPDF(unittest.TestCase):
    def _create_sample_pdf(self, pdf_path: Path) -> None:
        doc = fitz.open()
        # Page 1: text + drawn 2x2 table
        p1 = doc.new_page()
        p1.insert_text((50, 50), "Quarterly Revenue Report\nOverview of Q1 results.")
        # Draw a simple 2x2 table grid so fitz.find_tables() detects it
        rows, cols = 2, 2
        x0, y0, cw, ch = 50, 100, 120, 28
        for r in range(rows + 1):
            p1.draw_line((x0, y0 + r * ch), (x0 + cols * cw, y0 + r * ch))
        for c in range(cols + 1):
            p1.draw_line((x0 + c * cw, y0), (x0 + c * cw, y0 + rows * ch))
        cells = [["Metric", "Value"], ["Revenue", "$120K"]]
        for r in range(rows):
            for c in range(cols):
                p1.insert_text((x0 + c * cw + 6, y0 + r * ch + 18), cells[r][c])

        # Page 2: equation + embedded image
        p2 = doc.new_page()
        p2.insert_text((50, 50), "Architecture Overview\n$$E = mc^2$$\nFigure 1 shows the pipeline.")
        img = Image.new("RGB", (64, 64), color=(30, 120, 200))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        p2.insert_image(fitz.Rect(50, 120, 150, 220), stream=buf.getvalue())

        doc.save(str(pdf_path))
        doc.close()

    def test_parse_pdf_extracts_doc_table_equation_and_image_refs(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "report.pdf"
            self._create_sample_pdf(pdf_path)

            chunks, img_refs = parse_pdf_file(pdf_path, "report.pdf", "hashpdf")
            doc_chunks = [c for c in chunks if c.modality == "doc"]
            table_chunks = [c for c in chunks if c.modality == "table"]
            eq_chunks = [c for c in chunks if c.modality == "equation"]

            self.assertGreaterEqual(len(doc_chunks), 2)
            self.assertTrue(any(c.page == 1 and "Quarterly Revenue Report" in c.content for c in doc_chunks))
            self.assertTrue(any(c.page == 2 and "Architecture Overview" in c.content for c in doc_chunks))

            self.assertGreaterEqual(len(table_chunks), 1)
            self.assertEqual(table_chunks[0].page, 1)
            self.assertIn("Revenue", table_chunks[0].content)
            self.assertIn("$120K", table_chunks[0].content)

            self.assertEqual(len(eq_chunks), 1)
            self.assertEqual(eq_chunks[0].page, 2)
            self.assertIn("E = mc^2", eq_chunks[0].content)

            self.assertEqual(len(img_refs), 1)
            self.assertEqual(img_refs[0]["page"], 2)
            self.assertIn("Architecture Overview", img_refs[0]["context"])

    def test_parse_pdf_respects_page_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "many.pdf"
            doc = fitz.open()
            for i in range(5):
                page = doc.new_page()
                page.insert_text((50, 50), f"Page number {i + 1}")
            doc.save(str(pdf_path))
            doc.close()

            chunks, _ = parse_pdf_file(pdf_path, "many.pdf", "h2", max_pages=2)
            pages = {c.page for c in chunks}
            self.assertEqual(pages, {1, 2})


if __name__ == "__main__":
    unittest.main()
