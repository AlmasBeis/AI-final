import csv
import json
import unittest
from unittest.mock import patch

import numpy as np

from src.book import Book, locate, mentions, strip_gutenberg
from src.config import load_config, resolve
from src.detective import Detective, ask, clean_suspects, verified_clues

SECRET = "Zanzibarov"


class FakeEmbedder:
    def encode(self, texts, **kwargs):
        return np.array([[len(t) % 7 + 1, t.count("a") + 1, 1.0] for t in texts], dtype="float32")


def make_book():
    read = "Anna Reed was found dead in the library. John Grey had quarrelled with Anna Reed. " * 20
    text = read + f"The murderer was {SECRET}. " * 20
    book = Book("case.txt", text, [0])
    for start in range(0, len(text), 300):
        end = min(start + 400, len(text))
        book.chunks.append({"id": str(start), "start": start, "end": end, "text": text[start:end]})
    book.vectors = np.asarray(FakeEmbedder().encode([c["text"] for c in book.chunks]))
    return book, len(read.rstrip())


class DetectiveTests(unittest.TestCase):
    def test_unread_text_never_reaches_the_model(self):
        book, cutoff = make_book()
        prompts = []

        def fake_chat(cfg, messages, schema=None):
            prompts.append(json.dumps(messages))
            if "victim" in schema["properties"]:
                return json.dumps({"crime": "murder", "victim": "Anna Reed", "suspects": [
                    {"name": "John Grey", "role": "guest"}, {"name": "Anna Reed", "role": "victim"},
                    {"name": SECRET, "role": "invented"}]})
            if "clues" in schema["properties"]:
                return json.dumps({"analysis": "a", "motive": "quarrel", "alibi": "-", "alibi_confirmed": False, "lie": "-", "clues": [
                    {"id": 1, "quote": "John Grey had quarrelled with Anna", "meaning": "anger", "points": "guilty"}]})
            return json.dumps({"reasoning": "quarrel", "ranking": [{"name": "John Grey", "score": 70, "reason": "q"}]})

        with patch("src.detective.chat", fake_chat):
            res = Detective(load_config(), FakeEmbedder()).predict(book, cutoff=cutoff)
        self.assertEqual(len(prompts), 3)
        self.assertNotIn(SECRET, "".join(prompts))
        self.assertEqual([p["name"] for p in res["ranking"]], ["John Grey"])
        self.assertEqual(res["ranking"][0]["share"], 100)
        self.assertEqual(len(res["ranking"][0]["clues"]), 1)

    def test_every_search_stops_at_the_bookmark(self):
        book, _ = make_book()
        for cutoff in range(50, len(book.text), 170):
            part = book.read_until(cutoff)
            part.embed_cut(lambda t: FakeEmbedder().encode([t])[0])
            self.assertTrue(all(c["end"] <= cutoff and c["text"] == book.text[c["start"]:c["end"]]
                                for c in part.search("murderer " + SECRET, [1, 1, 1], 99)))

    def test_chunk_positions_are_exact_with_a_token_splitter(self):
        # Regression: a wrong start index of -1 let the solution pass the bookmark filter.
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        settings = load_config()["detective"]
        for path in resolve(settings["samples_dir"]).glob("*.txt"):
            text = path.read_text(encoding="utf-8")
            splitter = RecursiveCharacterTextSplitter(chunk_size=120, chunk_overlap=20,
                                                      length_function=lambda t: len(t.split()))
            chunks = locate(text, splitter.split_text(text))
            self.assertEqual(chunks[0]["start"], 0)
            self.assertTrue(all(text[c["start"]:c["end"]] == c["text"] for c in chunks))
            self.assertLessEqual(len(text.rstrip()) - chunks[-1]["end"], 0)
        with self.assertRaises(ValueError):
            locate("abc", ["zzz"])

    def test_bookmark_ends_on_a_sentence(self):
        book, _ = make_book()
        for percent in (10, 33, 60):
            cutoff = book.cutoff(percent)
            self.assertEqual(book.text[cutoff - 1], ".")
            self.assertLessEqual(cutoff, len(book.text) * percent / 100)

    def test_empty_answers_are_retried_with_another_seed(self):
        seeds, answers = [], iter(["", "", '{"a": 1}'])

        def fake_chat(cfg, messages, schema=None):
            seeds.append(cfg["llm"]["seed"])
            return next(answers)

        with patch("src.detective.chat", fake_chat):
            self.assertEqual(ask({"llm": {"seed": 1, "temperature": 0}}, "t", {"properties": {"a": {}}}), {"a": 1})
        self.assertEqual(seeds, [1, 2, 3])

    def test_names(self):
        self.assertEqual(mentions("Денис Лапин", "Лапина не было. Лапину звонили."), 2)
        self.assertEqual(mentions("Ann Lee", "Leeds"), 0)
        people = [{"name": n} for n in ("Mrs Reed", "John Grey", "Grey", "Anna Reed", "Nobody")]
        kept = clean_suspects(people, "Anna Reed", "Mrs Reed, Anna Reed and John Grey", 6)
        self.assertEqual([p["name"] for p in kept], ["Mrs Reed", "John Grey"])

    def test_invented_quotes_are_dropped(self):
        book, cutoff = make_book()
        clue = dict(id=99, meaning="m", points="guilty")
        found = verified_clues([dict(clue, quote="“John Grey had quarrelled with Anna Reed.”"),
                                dict(clue, quote="John Grey bought a knife")],
                               book.chunks[:2], book.read_until(cutoff))
        self.assertEqual(len(found), 1)

    def test_gutenberg_licence_is_removed(self):
        text = "x\n*** START OF THE PROJECT GUTENBERG EBOOK A ***\nStory\n*** END OF THE PROJECT GUTENBERG EBOOK A ***\ny"
        self.assertEqual(strip_gutenberg(text), "Story")

    def test_samples_hide_the_solution_after_the_reveal_mark(self):
        settings = load_config()["detective"]
        with open(resolve(settings["cases_file"]), encoding="utf-8") as f:
            cases = list(csv.DictReader(f))
        for case in cases:
            text = (resolve(settings["samples_dir"]) / case["file"]).read_text(encoding="utf-8")
            self.assertEqual(text.count(case["reveal"]), 1, case["file"])
            self.assertIn(case["killer"], case["suspects"].split(";"))
            self.assertTrue(mentions(case["killer"], text[:text.index(case["reveal"])]))


if __name__ == "__main__":
    unittest.main()
