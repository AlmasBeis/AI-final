"""Step 1 - Parse PDF/DOCX files from data/raw/<COURSE>/ into pages.jsonl.

Each output line: {"course", "file", "page", "text"}.
Usage: python -m src.ingest [--config config.yaml]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Dict, List

import docx
import pymupdf
from docx.table import Table
from docx.text.paragraph import Paragraph

from src.config import load_config, resolve

PAGE_NUM_RE = re.compile(r"(?:page|стр\.?)\s*(\d+)(?:\s*(?:/|of|из)\s*\d+)?", re.I)


def restore_tables(path: Path, pages: List[Dict]) -> None:
    """Use reviewed transcriptions only for the exact scan and matched boundaries."""
    sidecar = path.with_suffix(".tables.json")
    if not sidecar.exists():
        return
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != data["sha256"]:
        print(f"WARNING: changed PDF, skipping {sidecar.name}")
        return
    for table in data["tables"]:
        page = pages[table["page"] - 1]
        before, start, rest = page["text"].partition(table["start"])
        _, end, after = rest.partition(table["end"])
        if not start or not end:
            print(f"WARNING: table boundaries missing in {path.name} p.{page['page']}")
            continue
        page["text"] = before + "\n".join(table["lines"]) + "\n" + end + after


def ocr_page(page, language: str, dpi: int) -> str:
    image = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
    try:
        result = subprocess.run(
            ["tesseract", "stdin", "stdout", "-l", language],
            input=image.tobytes("png"), capture_output=True, timeout=120, check=True,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("Install Tesseract OCR and add tesseract to PATH.") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(exc.stderr.decode("utf-8", errors="replace")) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Tesseract timed out after 120 seconds") from exc
    return result.stdout.decode("utf-8").strip()


def parse_pdf(path: Path, min_chars: int = 50, language: str = "eng", dpi: int = 250) -> List[Dict]:
    pages = []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text")
            if len(text.strip()) < min_chars:
                print(f"OCR: {path.name} p.{i}", flush=True)
                try:
                    recognized = ocr_page(page, language, dpi)
                except RuntimeError as exc:
                    raise RuntimeError(f"{path.name} p.{i}: {exc}") from exc
                if len(recognized) > len(text.strip()):
                    text = recognized
            pages.append({"page": i, "text": text})
    restore_tables(path, pages)
    return pages


def _table_to_text(table: Table) -> str:
    rows = []
    for row in table.rows:
        cells = [" ".join(c.text.split()) for c in row.cells]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def parse_docx(path: Path) -> List[Dict]:
    """DOCX has no pages: every Heading starts a new section, and the section number is used as 'page'."""
    d = docx.Document(path)
    sections: List[List[str]] = [[]]
    for block in d.element.body.iterchildren():
        tag = block.tag.split("}")[-1]
        if tag == "p":
            para = Paragraph(block, d)
            text = para.text.strip()
            if not text:
                continue
            style = para.style.name if para.style is not None else ""
            if style.startswith("Heading") and sections[-1]:
                sections.append([])
            sections[-1].append(text)
        elif tag == "tbl":
            sections[-1].append(_table_to_text(Table(block, d)))
    return [{"page": i, "text": "\n".join(s)} for i, s in enumerate(sections, start=1) if s]


def clean_pages(pages: List[Dict], ratio: float) -> List[Dict]:
    """Only remove running text at the same edge. Bare numbers may be data."""
    split = [[line.strip() for line in p["text"].splitlines() if line.strip()] for p in pages]
    edges = {i: Counter(lines[i] for lines in split if len(lines) >= 3) for i in (0, -1)}
    out = []
    for p, lines in zip(pages, split):
        kept = lines.copy()
        if len(lines) >= 3:
            for i in (-1, 0):
                line = lines[i]
                label = PAGE_NUM_RE.fullmatch(line)
                repeated = (len(pages) >= 3 and edges[i][line] / len(pages) > ratio
                            and len(line) < 100 and not re.search(r"[\d|%]", line))
                if (label and int(label[1]) == p["page"]) or repeated:
                    kept.pop(i)
        text = re.sub(r"[ \t]+", " ", "\n".join(kept)).strip()
        out.append({**p, "text": text})
    return out


def has_table_data(text: str) -> bool:
    return any(("|" in line and line.strip(" |")) or
               (len(text.splitlines()) > 1 and re.fullmatch(r"\d+(?:[.,]\d+)?%?", line))
               for line in text.splitlines())


def course_files(raw_dir: Path):
    for path in sorted(raw_dir.rglob("*")):
        rel = path.relative_to(raw_dir)
        if len(rel.parts) < 2 or any(part.startswith((".", "~$")) for part in rel.parts):
            continue
        if path.suffix.lower() in {".pdf", ".docx"} and path.is_file():
            yield rel.parts[0], Path(*rel.parts[1:]).as_posix(), path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)

    raw_dir = resolve(cfg["paths"]["raw_dir"])
    out_path = resolve(cfg["paths"]["pages_file"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    min_chars = cfg["ingest"]["min_chars_per_page"]

    n_files = n_pages = 0
    low_text: List[str] = []
    temp_path = out_path.with_suffix(".jsonl.tmp")
    with open(temp_path, "w", encoding="utf-8") as f:
        for course, filename, path in course_files(raw_dir):
            ext = path.suffix.lower()
            if ext == ".pdf":
                pages = parse_pdf(path, min_chars, cfg["ingest"].get("ocr_language", "eng"),
                                  cfg["ingest"].get("ocr_dpi", 250))
            elif ext == ".docx":
                pages = parse_docx(path)
            else:
                continue
            # DOCX sections have no physical page margins.
            cleaned = clean_pages(pages, cfg["ingest"]["header_footer_ratio"]) if ext == ".pdf" else pages
            for p in cleaned:
                if len(p["text"]) < min_chars and not has_table_data(p["text"]):
                    low_text.append(f"{course}/{filename} p.{p['page']}")
                    continue
                rec = {"course": course, "file": filename, "page": p["page"], "text": p["text"]}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_pages += 1
            n_files += 1

    temp_path.replace(out_path)
    print(f"Parsed {n_files} files -> {n_pages} pages -> {out_path}")
    if low_text:
        print(f"\n{len(low_text)} pages skipped with < {min_chars} chars (title slides, images or scans):")
        for item in low_text[:30]:
            print("  ", item)
        if len(low_text) > 30:
            print(f"   ... and {len(low_text) - 30} more")


if __name__ == "__main__":
    main()
