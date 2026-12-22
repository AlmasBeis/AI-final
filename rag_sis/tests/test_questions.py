import csv
import re
from collections import Counter
import unittest

from src.config import load_config, resolve


class DatasetTests(unittest.TestCase):
    def test_splits_and_sources(self):
        paths = load_config()["paths"]
        ids, questions = set(), set()
        for key in ("pilot_file", "questions_file"):
            with resolve(paths[key]).open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            courses = {"CSE2378", "CSM", "PaDP", "NLP", "PP1"}
            self.assertEqual({r["course"] for r in rows}, courses)
            counts = (3, 3, 1, 1, 1, 1) if key == "pilot_file" else (12, 12, 4, 6, 4, 2)
            types = ("factual", "definition", "policy", "paraphrase", "multi-hop", "unanswerable")
            for course in courses:
                subset = [r for r in rows if r["course"] == course]
                self.assertEqual(Counter(r["type"] for r in subset), dict(zip(types, counts)))
                russian = sum(bool(re.search("[а-яё]", r["question"], re.I)) for r in subset)
                self.assertEqual(russian * 2, len(subset))
            for row in rows:
                with self.subTest(question=row["id"]):
                    question = " ".join(row["question"].casefold().split())
                    self.assertNotIn(None, row)
                    self.assertIn(row["type"], types)
                    self.assertTrue(question and row["id"] and row["reference_answer"].strip())
                    self.assertNotIn(row["id"], ids)
                    self.assertNotIn(question, questions)
                    ids.add(row["id"])
                    questions.add(question)
                    if row["type"] == "unanswerable":
                        self.assertEqual((row["source_file"], row["source_page"]), ("", ""))
                        continue
                    files = row["source_file"].split(";")
                    pages = row["source_page"].split(";")
                    self.assertEqual(len(files), len(pages))
                    if row["type"] == "multi-hop":
                        self.assertGreaterEqual(len(set(files)), 2)
                    for filename, page in zip(files, pages):
                        path = resolve(paths["raw_dir"]) / row["course"] / filename
                        self.assertTrue(path.is_file(), path)
                        self.assertGreater(int(page), 0)
