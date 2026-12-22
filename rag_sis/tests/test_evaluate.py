import unittest

from src.evaluate import gold_pairs, score_at_k


class RetrievalTests(unittest.TestCase):
    def test_chunk_ranks_and_distinct_pages(self):
        gold = {("a.pdf", 1), ("b.pdf", 2)}
        sources = [dict(course=c, file=f, page=p) for c, f, p in [
            ("other", "a.pdf", 1), ("CSM", "a.pdf", 1),
            ("CSM", "a.pdf", 1), ("CSM", "b.pdf", 2)]]
        self.assertEqual(score_at_k(sources, gold, 1, "CSM"),
                         dict(hit=0, recall=0, rr=0, full=0))
        self.assertEqual(score_at_k(sources, gold, 3, "CSM"),
                         dict(hit=1, recall=0.5, rr=0.5, full=0))
        self.assertEqual(score_at_k(sources, gold, 4, "CSM"),
                         dict(hit=1, recall=1, rr=0.5, full=1))

    def test_missing_references_are_not_misses(self):
        self.assertEqual(score_at_k([], set(), 5, "CSM"), {})
        self.assertEqual(score_at_k([], {("a", 1)}, 5, "CSM")["recall"], 0)

    def test_malformed_input(self):
        with self.assertRaises(ValueError):
            gold_pairs(dict(source_file="a;b", source_page="1"))
        with self.assertRaises(ValueError):
            score_at_k([], {("a", 1)}, 0, "CSM")
