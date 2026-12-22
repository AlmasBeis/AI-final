import json
import unittest
from unittest.mock import patch

from src.generate import grounded_answer, validate_facts


class CitationTests(unittest.TestCase):
    docs = [dict(course="X", file="file.pdf", page=7, text="Term: Fall\n2026")]

    def response(self, i=1, quote="Fall 2026", answer="Осень 2026"):
        return json.dumps({"facts": [dict(id=i, quote=quote, answer=answer)]})

    def test_invalid_fact(self):
        for raw in (self.response(0), self.response(2), self.response(True),
                    self.response(quote="Spring"), self.response(quote=" "),
                    self.response(answer="Fall [file, p. 2]")):
            with self.assertRaises(ValueError):
                validate_facts(raw, self.docs)

    def test_quote_reassignment_requires_unique_match(self):
        other = dict(self.docs[0], page=8, text="Another excerpt")
        raw = self.response(i=2, quote="Term: Fall 2026")
        evidence = validate_facts(raw, self.docs + [other])
        self.assertEqual(evidence[0]["id"], 1)
        self.assertEqual(evidence[0]["citation"], "[X/file.pdf, p. 7]")
        with self.assertRaises(ValueError):
            validate_facts(raw, self.docs + [other] + self.docs)
        with self.assertRaises(ValueError):
            validate_facts(self.response(i=2), self.docs + [other])

    @patch("src.generate.chat")
    def test_retry_and_citation(self, chat):
        chat.side_effect = ["bad json", self.response()]
        answer, facts, status = grounded_answer({}, "Когда?", self.docs)
        self.assertEqual(status, "cited")
        self.assertEqual(answer, "Осень 2026 [X/file.pdf, p. 7]")
        self.assertEqual(facts[0]["quote"], "Fall 2026")

    @patch("src.generate.chat")
    def test_refusals(self, chat):
        self.assertEqual(grounded_answer({}, "When?", [])[2], "no_sources")
        chat.assert_not_called()
        chat.return_value = '{"facts":[]}'
        self.assertEqual(grounded_answer({}, "When?", self.docs)[2], "no_answer")
        chat.return_value = self.response(quote="wrong")
        self.assertEqual(grounded_answer({}, "When?", self.docs)[2], "invalid_evidence")
        self.assertEqual(chat.call_count, 3)
