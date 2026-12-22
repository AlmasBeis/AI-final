import unittest
from unittest.mock import Mock

from src.lexical import BM25, fuse, tokens
from src.retrieve import rerank


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.index = BM25(dict(ids=["a", "b", "c"],
                               documents=["GDPR GDPR GDPR", "GDPR privacy data", "GDPR"],
                               metadatas=[dict(course=c) for c in ("A", "A", "B")]))

    def test_terms_and_filter(self):
        self.assertEqual(tokens("Что такое GDPR? Данные_2026"), ["такое", "gdpr", "данные", "2026"])
        results = self.index.search("gdpr", 5, "A")
        self.assertEqual([r["id"] for r in results], ["a", "b"])
        self.assertEqual(self.index.search("unmatched", 5), [])

    def test_rank_fusion(self):
        a, b, c = [dict(id=x, score=99) for x in "abc"]
        results = fuse([a, b], [c, b], 3)
        self.assertEqual([r["id"] for r in results], ["b", "a", "c"])
        self.assertAlmostEqual(results[0]["score"], 2 / 12)
        self.assertEqual(b["score"], 99)
        self.assertEqual(fuse([a, b], [], 1)[0]["id"], "a")

    def test_rerank_preserves_sources_and_breaks_ties_by_hybrid_rank(self):
        docs = [dict(id=i, course="CSM", file="a.pdf", page=i, text=str(i), score=1/i)
                for i in (1, 2, 3)]
        model = Mock()
        model.predict.return_value = [-1, 2, 2]
        results = rerank(model, "question", docs, 2, 8)
        self.assertEqual([r["page"] for r in results], [2, 3])
        self.assertEqual(results[0]["hybrid_score"], 0.5)
        self.assertEqual(results[0]["score"], 2)
        self.assertEqual(docs[1]["score"], 0.5)
        self.assertEqual(model.predict.call_args.args[0][0], ("question", "CSM / a.pdf\n1"))

    def test_empty_and_invalid_prediction(self):
        model = Mock()
        self.assertEqual(rerank(model, "q", [], 5, 8), [])
        model.predict.assert_not_called()
        model.predict.return_value = []
        with self.assertRaises(ValueError):
            rerank(model, "q", [dict(course="A", file="x", text="y")], 1, 8)
