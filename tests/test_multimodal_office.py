import tempfile
import unittest
from pathlib import Path

import docx
import openpyxl
from pptx import Presentation
from pptx.util import Inches

from multimodal import parse_docx_file, parse_pptx_file, parse_xlsx_file


class TestMultimodalOffice(unittest.TestCase):
    def test_parse_docx_extracts_paragraphs_and_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "spec.docx"
            d = docx.Document()
            d.add_heading("System Spec", level=1)
            d.add_paragraph("LocalRAG supports offline multimodal indexing.")
            tbl = d.add_table(rows=2, cols=2)
            tbl.cell(0, 0).text = "Component"
            tbl.cell(0, 1).text = "VRAM"
            tbl.cell(1, 0).text = "Qwen2.5-VL"
            tbl.cell(1, 1).text = "2.5GB"
            d.save(str(p))

            chunks = parse_docx_file(p, "spec.docx", "hdocx")
            docs = [c for c in chunks if c.modality == "doc"]
            tables = [c for c in chunks if c.modality == "table"]

            self.assertGreaterEqual(len(docs), 1)
            self.assertTrue(any("offline multimodal indexing" in c.content for c in docs))
            self.assertEqual(len(tables), 1)
            self.assertIn("Qwen2.5-VL", tables[0].content)
            self.assertIn("2.5GB", tables[0].content)

    def test_parse_pptx_extracts_slides_and_tables_with_page_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "deck.pptx"
            prs = Presentation()
            s1 = prs.slides.add_slide(prs.slide_layouts[1])
            s1.shapes.title.text = "Roadmap"
            s1.placeholders[1].text = "Phase 1: Schema v3"

            s2 = prs.slides.add_slide(prs.slide_layouts[5])
            tbl_shape = s2.shapes.add_table(2, 2, Inches(1), Inches(1), Inches(4), Inches(1.5))
            tbl = tbl_shape.table
            tbl.cell(0, 0).text = "Model"
            tbl.cell(0, 1).text = "Role"
            tbl.cell(1, 0).text = "Jina"
            tbl.cell(1, 1).text = "Embedder"
            prs.save(str(p))

            chunks = parse_pptx_file(p, "deck.pptx", "hpptx")
            docs = [c for c in chunks if c.modality == "doc"]
            tables = [c for c in chunks if c.modality == "table"]

            self.assertTrue(any(c.page == 1 and "Phase 1: Schema v3" in c.content for c in docs))
            self.assertEqual(len(tables), 1)
            self.assertEqual(tables[0].page, 2)
            self.assertIn("Embedder", tables[0].content)

    def test_parse_xlsx_extracts_sheets_as_tables_with_row_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "metrics.xlsx"
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "Benchmarks"
            ws.append(["Engine", "LatencyMs"])
            ws.append(["Rust", 9.2])
            ws.append(["NumPy", 12.6])
            wb.save(str(p))
            wb.close()

            chunks = parse_xlsx_file(p, "metrics.xlsx", "hxlsx")
            self.assertEqual(len(chunks), 1)
            self.assertEqual(chunks[0].modality, "table")
            self.assertEqual(chunks[0].page, 1)
            self.assertIn("Benchmarks", chunks[0].symbol)
            self.assertIn("9.2", chunks[0].content)


if __name__ == "__main__":
    unittest.main()
