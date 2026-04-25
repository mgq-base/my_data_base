from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class NoteRef:
    title: str
    filename: str


_INVALID_FS_CHARS = r'<>:"/\\|?*'
_INVALID_RE = re.compile(f"[{re.escape(_INVALID_FS_CHARS)}]")


def title_to_filename(title: str, suffix: str = ".md") -> str:
    """
    Convert an Obsidian-style title to a safe filename.
    Keeps CJK characters intact; normalizes Unicode; strips illegal characters.
    """
    t = unicodedata.normalize("NFKC", title).strip()
    t = _INVALID_RE.sub("_", t)
    t = re.sub(r"\s+", " ", t).strip()
    t = t.rstrip(". ")
    if not t:
        t = "untitled"
    if not t.lower().endswith(suffix.lower()):
        t += suffix
    return t


def filename_to_title(path: str | Path) -> str:
    p = Path(path)
    return p.stem


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

