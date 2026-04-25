from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .config import Config


WIKILINK_RE = re.compile(r"\[\[([^\[\]\|#]+)(?:\|[^\[\]]+)?\]\]")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


@dataclass(frozen=True)
class WikiPage:
    path: Path
    title: str
    text: str


def _load_pages(wiki_dir: Path) -> list[WikiPage]:
    pages: list[WikiPage] = []
    for p in sorted(wiki_dir.rglob("*.md")):
        if not p.is_file():
            continue
        # Skip Obsidian internal folders
        if ".obsidian" in p.parts:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = p.read_text(encoding="utf-8", errors="replace")
        pages.append(WikiPage(path=p, title=p.stem, text=text))
    return pages


def lint_wiki(cfg: Config, report_path: str | Path | None = None) -> dict:
    report_path = Path(report_path) if report_path else (cfg.wiki_dir / "_健康检查报告.md")
    cfg.wiki_dir.mkdir(parents=True, exist_ok=True)

    pages = _load_pages(cfg.wiki_dir)
    title_to_page = {p.title: p for p in pages}

    deadlinks: dict[str, list[str]] = {}
    incoming: dict[str, set[str]] = {p.title: set() for p in pages}

    for p in pages:
        links = [m.group(1).strip() for m in WIKILINK_RE.finditer(p.text)]
        for t in links:
            if not t:
                continue
            if t in title_to_page:
                incoming[t].add(p.title)
            else:
                deadlinks.setdefault(p.title, []).append(t)

    orphans = sorted([t for t, inc in incoming.items() if len(inc) == 0 and t != "README"])

    md_lines: list[str] = []
    md_lines.append("# Wiki 健康检查报告")
    md_lines.append("")
    md_lines.append(f"**检查时间**：{_utc_now_iso()}")
    md_lines.append("")
    md_lines.append("## 程序自动检测结果")
    md_lines.append("")
    md_lines.append("### 死链列表")
    if not deadlinks:
        md_lines.append("无")
    else:
        for page_title in sorted(deadlinks.keys()):
            uniq = sorted(set(deadlinks[page_title]))
            md_lines.append(f"- **{page_title}** 中引用了不存在的页面：{', '.join(f'[[{x}]]' for x in uniq)}")
    md_lines.append("")
    md_lines.append("### 孤立页面")
    if not orphans:
        md_lines.append("无")
    else:
        md_lines.append("以下页面未被任何页面引用：" + ", ".join(f"[[{t}]]" for t in orphans))
    md_lines.append("")

    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    return {"deadlinks": deadlinks, "orphans": orphans, "report_path": str(report_path)}

