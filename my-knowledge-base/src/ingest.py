from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RawDoc:
    path: Path
    text: str


def iter_raw_text_files(raw_dir: Path) -> list[Path]:
    if not raw_dir.exists():
        return []
    paths: list[Path] = []
    for ext in (".txt", ".md"):
        paths.extend(sorted(raw_dir.rglob(f"*{ext}")))
    return [p for p in paths if p.is_file()]


def load_raw_docs(raw_dir: Path, encoding: str = "utf-8") -> list[RawDoc]:
    docs: list[RawDoc] = []
    for p in iter_raw_text_files(raw_dir):
        try:
            text = p.read_text(encoding=encoding)
        except UnicodeDecodeError:
            # Windows users often have ANSI/GBK text snippets.
            text = p.read_text(encoding="utf-8", errors="replace")
        docs.append(RawDoc(path=p, text=text))
    return docs

