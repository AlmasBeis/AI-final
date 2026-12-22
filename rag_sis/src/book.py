"""Load a novel and expose only the part the reader has already read.

Everything after the bookmark is removed here, before search and before any prompt.
"""
from __future__ import annotations

import hashlib
import io
import re
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np

from src.config import resolve
from src.lexical import BM25, fuse

FORMATS = ("txt", "pdf", "epub", "fb2", "docx")
GUTENBERG = re.compile(r"\*\*\* ?(START|END) OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*", re.I)
TITLES = set("mr mrs ms miss dr sir lady lord captain colonel inspector professor the "
             "мистер миссис мисс доктор сэр леди лорд капитан полковник инспектор следователь профессор".split())


def decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def strip_gutenberg(text: str) -> str:
    marks = {m[1].upper(): m for m in GUTENBERG.finditer(text)}
    start = marks["START"].end() if "START" in marks else 0
    end = marks["END"].start() if "END" in marks else len(text)
    return text[start:end].strip()


def read_pages(name: str, data: bytes) -> List[str]:
    kind = Path(name).suffix.lower().lstrip(".")
    if kind == "txt":
        return [strip_gutenberg(decode(data).replace("\r\n", "\n"))]
    if kind == "docx":
        from src.ingest import parse_docx

        return ["\n".join(p["text"] for p in parse_docx(io.BytesIO(data)))]
    if kind in FORMATS:
        import pymupdf

        with pymupdf.open(stream=data, filetype=kind) as doc:
            return [page.get_text("text").strip() for page in doc]
    raise ValueError(f"Unsupported format: {name}. Use {', '.join(FORMATS)}.")


def stem(word: str) -> str:
    """Drop Russian case endings, keep Latin words intact."""
    word = word.casefold()
    return word[:max(3, len(word) - 2)] if re.search("[а-яё]", word) else word


def name_words(name: str) -> List[str]:
    words = [w for w in re.findall(r"[^\W\d_]+", name) if len(w) > 2]
    return [w for w in words if w.casefold() not in TITLES] or words


def mentions(name: str, text: str) -> int:
    """How often the most frequent word of a name occurs in the text."""
    counts = [len(re.findall(rf"\b{re.escape(stem(w))}" + ("" if re.search("[А-Яа-яЁё]", w) else r"\b"),
                             text.casefold())) for w in name_words(name)]
    return max(counts, default=0)


def frequent_names(text: str, limit: int = 15) -> List[str]:
    """Capitalised words in the middle of a sentence, grouped by stem."""
    forms: Dict[str, Counter] = {}
    for word in re.findall(r"(?<=[a-zа-яё,;] )[A-ZА-ЯЁ][a-zа-яё]{2,}", text):
        if word.casefold() not in TITLES:
            forms.setdefault(stem(word), Counter())[word] += 1
    ranked = sorted(forms.values(), key=lambda c: -sum(c.values()))
    return [c.most_common(1)[0][0] for c in ranked[:limit] if sum(c.values()) > 1]


def cast_list(text: str, limit: int = 24) -> str:
    """Names from the whole read part, each with one sentence that shows who or what it is."""
    lines = []
    for name in frequent_names(text, limit):
        hits = [m.start() for m in re.finditer(rf"\b{name}", text)]
        at = hits[len(hits) // 3]
        lines.append(f"- {name} ({len(hits)}x): …{' '.join(text[max(0, at - 60):at + 70].split())}…")
    return "\n".join(lines)


def locate(text: str, pieces: List[str]) -> List[Dict]:
    """Find the exact place of every chunk.

    LangChain's add_start_index mixes token and character lengths and returns -1 for some chunks.
    Such a chunk looks like the first page and would leak the ending past the bookmark.
    """
    chunks, start = [], -1
    for i, piece in enumerate(pieces):
        start = text.find(piece, start + 1)
        if start < 0:
            raise ValueError(f"Chunk {i} was not found in the book text")
        chunks.append({"id": str(i), "start": start, "end": start + len(piece), "text": piece})
    return chunks


@dataclass
class Book:
    name: str
    text: str
    page_starts: List[int]
    chunks: List[Dict] = field(default_factory=list)
    vectors: np.ndarray = None

    @classmethod
    def load(cls, name: str, data: bytes) -> "Book":
        pages = [p for p in read_pages(name, data)]
        text, starts = "", []
        for page in pages:
            starts.append(len(text))
            text += page + "\n\n"
        text = text.rstrip()
        if len(text) < 500:
            raise ValueError("В файле почти нет текста. Если это скан, сначала распознайте его.")
        return cls(name, text, starts)

    def position(self, offset: int) -> str:
        percent = f"{100 * offset / len(self.text):.0f}%"
        if len(self.page_starts) < 2:
            return percent
        return f"стр. {bisect_right(self.page_starts, offset)}, {percent}"

    def cutoff(self, percent: float) -> int:
        """Move the bookmark back to the end of a complete sentence."""
        limit = int(len(self.text) * percent / 100)
        if limit >= len(self.text):
            return len(self.text)
        ends = [m.end() for m in re.finditer(r"[.!?…][»\"”’)]*(?=\s)", self.text[:limit + 1])]
        return ends[-1] if ends else limit

    def index(self, cfg: dict, embedder=None) -> "Book":
        """Split and embed once. Each vector depends on its own chunk only."""
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        from transformers import AutoTokenizer

        size, overlap = cfg["chunking"]["chunk_size"], cfg["chunking"]["chunk_overlap"]
        splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            AutoTokenizer.from_pretrained(cfg["embedding"]["model"]), chunk_size=size, chunk_overlap=overlap,
            separators=["\n\n", "\n", ". ", " ", ""])
        self.chunks = locate(self.text, splitter.split_text(self.text))
        key = hashlib.sha256(f"{cfg['embedding']['model']}|{size}|{overlap}|{self.text}".encode()).hexdigest()[:24]
        path = resolve(cfg["detective"]["cache_dir"]) / f"{key}.npy"
        if path.exists():
            self.vectors = np.load(path)
        if self.vectors is None or len(self.vectors) != len(self.chunks):
            from src.embedding import embed_passages

            self.vectors = np.asarray(embed_passages(embedder, [c["text"] for c in self.chunks],
                                                     cfg["embedding"]["batch_size"]), dtype="float32")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, self.vectors)
        return self

    def read_until(self, cutoff: int) -> "ReadPart":
        return ReadPart(self, cutoff)


class ReadPart:
    """Search over the pages before the bookmark. Later text never enters search or prompts."""

    def __init__(self, book: Book, cutoff: int):
        self.text = book.text[:cutoff]
        self.position = book.position
        keep, self.chunks = [], []
        for i, c in enumerate(book.chunks):
            if c["end"] <= cutoff:
                keep.append(i)
                self.chunks.append(c)
            elif c["start"] < cutoff:  # the chunk crosses the bookmark, keep only its read half
                keep.append(None)
                self.chunks.append(dict(c, end=cutoff, text=book.text[c["start"]:cutoff]))
        self._keep, self._vectors = keep, book.vectors
        self.lexical = BM25({"ids": [c["id"] for c in self.chunks],
                             "documents": [c["text"] for c in self.chunks],
                             "metadatas": [{"start": c["start"], "end": c["end"]} for c in self.chunks]})

    def embed_cut(self, embed) -> None:
        """Vectors of whole chunks are reused, the cut chunk is embedded again."""
        self.vectors = np.asarray([self._vectors[i] if i is not None else embed(c["text"])
                                   for i, c in zip(self._keep, self.chunks)], dtype="float32")

    def search(self, query: str, vector, k: int) -> List[Dict]:
        order = np.argsort(-(self.vectors @ np.asarray(vector, dtype="float32")))[:30]
        dense = [dict(self.chunks[i], score=0.0) for i in order]
        return fuse(dense, self.lexical.search(query, 30), k)
