"""Shared settings and path helpers. Every module reads config.yaml through here."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: Optional[str] = None) -> dict:
    p = Path(path) if path else ROOT / "config.yaml"
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(rel: str) -> Path:
    """Paths in config.yaml are relative to the project root."""
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


def chunk_size_of(cfg: dict, override: Optional[int] = None) -> int:
    return int(override or cfg["chunking"]["chunk_size"])


def chunks_path(cfg: dict, chunk_size: int) -> Path:
    return resolve(cfg["paths"]["chunks_file"].format(chunk_size=chunk_size))


def collection_name(chunk_size: int) -> str:
    """One Chroma collection per chunk size, so the pilot can compare them side by side."""
    return f"chunks_{chunk_size}"
