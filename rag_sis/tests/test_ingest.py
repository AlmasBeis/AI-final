import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import MagicMock, patch

import docx

from src.ingest import _table_to_text, clean_pages, course_files, has_table_data, parse_pdf, restore_tables


class CourseTests(unittest.TestCase):
    def test_nested_courses(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ["A/x.pdf", "A/unit/x.pdf", "B/x.pdf", "B/~$draft.docx", "top.pdf"]:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            self.assertEqual({(c, f) for c, f, _ in course_files(root)},
                             {("A", "x.pdf"), ("A", "unit/x.pdf"), ("B", "x.pdf")})


class TableTests(unittest.TestCase):
    def test_preserve_numeric_cells_and_repeated_body(self):
        pages = [{"page": n, "text": f"Header\nAssignment\n3\n3\n12%\nPage {n}"}
                 for n in range(1, 4)]
        for page in clean_pages(pages, 0.5):
            self.assertEqual(page["text"], "Assignment\n3\n3\n12%")
            self.assertTrue(has_table_data(page["text"]))
        self.assertFalse(has_table_data("1"))

    def test_docx_columns(self):
        table = docx.Document().add_table(rows=1, cols=4)
        for cell, value in zip(table.rows[0].cells, ["Test", "", "3", "3"]):
            cell.text = value
        self.assertEqual(_table_to_text(table), "Test |  | 3 | 3")

    def test_reviewed_scan(self):
        pdf = Path(__file__).resolve().parents[1] / "data/raw/CSE2378/CSE2378_syllabus.pdf"
        pages = [{"page": n, "text": ""} for n in range(1, 5)]
        pages[1]["text"] = "Type of activity ... COURSE CALENDAR"
        pages[3]["text"] = "Course assessment schedule ... Class sessions"
        with patch.object(Path, "read_bytes", return_value=b"another edition"):
            restore_tables(pdf, pages)
        self.assertIn("...", pages[1]["text"])
        restore_tables(pdf, pages)
        self.assertEqual(pages[1]["text"].count("implementation | 3"), 12)
        self.assertIn("Midterm | 8 | 12%", pages[3]["text"])
        self.assertTrue(pages[3]["text"].endswith("Class sessions"))


class PdfTests(unittest.TestCase):
    @patch("src.ingest.ocr_page", side_effect=["Recognized text", ""])
    @patch("src.ingest.pymupdf.open")
    def test_mixed_pdf(self, open_pdf, ocr):
        pages = [MagicMock() for _ in range(3)]
        for page, text in zip(pages, ["x" * 50, "", "Short"]):
            page.get_text.return_value = text
        open_pdf.return_value.__enter__.return_value = pages
        result = parse_pdf(Path("mixed.pdf"), language="eng+rus", dpi=200)
        self.assertEqual(result, [
            {"page": 1, "text": "x" * 50},
            {"page": 2, "text": "Recognized text"},
            {"page": 3, "text": "Short"},
        ])
        self.assertEqual(ocr.call_count, 2)
        ocr.assert_any_call(pages[1], "eng+rus", 200)

    @patch("src.ingest.subprocess.run", side_effect=FileNotFoundError)
    @patch("src.ingest.pymupdf.open")
    def test_missing_tesseract_reports_page(self, open_pdf, run):
        page = MagicMock()
        page.get_text.return_value = ""
        open_pdf.return_value.__enter__.return_value = [page]
        with self.assertRaisesRegex(RuntimeError, r"scan.pdf p.1: Install Tesseract"):
            parse_pdf(Path("scan.pdf"))
