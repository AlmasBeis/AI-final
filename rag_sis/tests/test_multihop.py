import unittest
from unittest.mock import Mock, patch

from src.multihop import answer_parts, decompose, interleave, week_row


class MultiHopTests(unittest.TestCase):
    def test_routing(self):
        self.assertFalse(decompose("What is privacy and data protection?"))
        self.assertFalse(decompose("Какие роли есть у врача и медсестры?"))
        self.assertEqual(len(decompose("Что такое риск и как его оценить?")), 2)
        plan = decompose("Совпадает ли тема лекции №12 в силлабусе и на слайде?")
        self.assertEqual([scope for _, scope in plan], ["syllabus", "lecture"])
        self.assertTrue(all("12" in q for q, _ in plan))

    def test_interleaved_sources(self):
        a, b, c = [dict(id=i) for i in range(3)]
        self.assertEqual(interleave([[a, b], [c, b]]), [a, c, b])

    def test_week_column(self):
        docs = [dict(text="Assignment | Week\n2 | 8"),
                dict(text="Week | Task\n12 | A\n2 | B", course="C", file="a", page=1)]
        self.assertEqual(week_row("task for week 2", docs)["quote"], "2 | B")
        self.assertIsNone(week_row("task for week 3", docs))

    @patch("src.multihop.grounded_answer")
    def test_dependency_and_global_indices(self, answer):
        retriever = Mock()
        retriever.search.side_effect = [[dict(id="a"), dict(id="b")], [dict(id="c")]]
        answer.side_effect = [
            ("", [dict(id=2, answer="Object Pool", citation="[b]")], "cited"),
            ("", [dict(id=1, answer="Reuse", citation="[c]")], "cited")]
        question = "Which pattern is next and how does it work?"
        _, evidence, status, docs, steps = answer_parts({}, retriever, question,
                                                      decompose(question), "C", 2, "dense")
        self.assertEqual(status, "cited")
        self.assertIn("Object Pool", steps[1]["query"])
        self.assertEqual([docs[e["id"] - 1]["id"] for e in evidence], ["b", "c"])
        self.assertTrue(all(call.kwargs["course"] == "C" for call in retriever.search.call_args_list))

    @patch("src.multihop.grounded_answer", return_value=("", [], "no_answer"))
    def test_schedule_to_definition(self, answer):
        table = dict(id="a", course="C", file="s", page=2,
                     text="Week | Task\n3 | Assignment 2. Observer implementation")
        intro = dict(id="b", text="Observer\nIntent\nNotify listeners.\nMotivation\nExample")
        retriever = Mock()
        retriever.search.side_effect = [[table], [dict(id="c", text="Example"), intro]]
        q = "Which pattern is assigned for week 3 and how does it work?"
        _, facts, status, _, steps = answer_parts({}, retriever, q, decompose(q), "C", 2, None)
        self.assertEqual(status, "partial")
        self.assertIn("Observer", steps[1]["query"])
        self.assertEqual(answer.call_args_list[0].args[2][0]["text"], "Notify listeners.")
        self.assertIn(facts[0]["quote"], table["text"])

    @patch("src.multihop.grounded_answer", return_value=("", [], "no_answer"))
    def test_missing_dependency(self, answer):
        retriever = Mock()
        retriever.search.return_value = []
        q = "What is the topic and why does it matter?"
        _, facts, status, _, _ = answer_parts({}, retriever, q, decompose(q), "C", 5, None)
        self.assertFalse(facts)
        self.assertEqual(status, "no_answer")
        retriever.search.assert_called_once()
