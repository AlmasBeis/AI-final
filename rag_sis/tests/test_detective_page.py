import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.book import Book

PAGE = str(Path(__file__).resolve().parent.parent / "pages" / "1_Детектив.py")


class FakeDetective:
    def __init__(self, cfg=None):
        pass

    def load(self, name, data):
        return Book.load(name, data)

    def predict(self, book, cutoff, progress):
        progress(0.5, "…")
        person = dict(name="John Grey", role="guest", share=100, reason="He lied.", motive="money", alibi="none",
                      alibi_confirmed=False, lie="-",
                      clues=[dict(quote="I was asleep", meaning="lie", points="guilty", position="40%")])
        return dict(victim="Ann", reasoning="John lied.", ranking=[person], read_percent=60.0, latency_s=1.0)


class DetectivePageTests(unittest.TestCase):
    def test_prediction_is_shown_and_cleared_when_the_bookmark_moves(self):
        with patch("src.detective.Detective", FakeDetective):
            page = AppTest.from_file(PAGE, default_timeout=30).run()
            self.assertFalse(page.exception)
            page.button[0].click().run()
            self.assertFalse(page.exception)
            self.assertEqual(page.subheader[0].value, "Главный подозреваемый: John Grey")
            page.slider[0].set_value(30).run()
            self.assertFalse(page.exception)
            self.assertEqual(len(page.subheader), 0)


if __name__ == "__main__":
    unittest.main()
