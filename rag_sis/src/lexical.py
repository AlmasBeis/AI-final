"""In-memory BM25 over Chroma chunks and reciprocal rank fusion."""
import math
import re
from collections import Counter, defaultdict
from heapq import nlargest


STOP = set(("a an the of to and in on at by for from with is are be do does did what which "
            "how who when where why as it this that according lecture "
            "и в на по с из от что как для к у какой какая какие какое где когда "
            "чем почему сколько ли это за лекции").split())


def tokens(text):
    return [word for word in re.findall(r"[^\W_]+", text.casefold()) if word not in STOP]


class BM25:
    def __init__(self, data):
        self.docs = {}
        self.postings = defaultdict(list)
        lengths = {}
        for key, text, meta in zip(data["ids"], data["documents"], data["metadatas"]):
            self.docs[key] = dict(meta, id=key, text=text)
            counts = Counter(tokens(text))
            lengths[key] = sum(counts.values())
            for term, freq in counts.items():
                self.postings[term].append((key, freq))
        n = len(lengths)
        avg = sum(lengths.values()) / max(n, 1) or 1
        self.norm = {key: 1.5 * (0.25 + 0.75 * length / avg) for key, length in lengths.items()}

    def search(self, question, k, course=None):
        scores = defaultdict(float)
        for term in dict.fromkeys(tokens(question)):
            hits = self.postings.get(term, ())
            idf = math.log1p((len(self.docs) - len(hits) + 0.5) / (len(hits) + 0.5))
            for key, freq in hits:
                if not course or self.docs[key]["course"] == course:
                    scores[key] += idf * freq * 2.5 / (freq + self.norm[key])
        best = nlargest(k, scores, key=lambda key: (scores[key], key))
        return [dict(self.docs[key], score=scores[key]) for key in best]


def fuse(dense, lexical, k, constant=10):
    scores = defaultdict(float)
    docs = {}
    for ranking in (dense, lexical):
        for rank, doc in enumerate(ranking, 1):
            key = doc["id"]
            docs[key] = doc
            scores[key] += 1 / (constant + rank)
    return [dict(docs[key], score=scores[key]) for key in nlargest(k, scores, key=scores.get)]
