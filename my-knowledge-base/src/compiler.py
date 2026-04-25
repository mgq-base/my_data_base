from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .config import Config
from .ingest import load_raw_docs
from .obsidian_compat import ensure_parent_dir, filename_to_title, title_to_filename


COMPILATION_PROMPT = """
你是一个知识编译器。请将以下原始资料整理成结构化的Markdown知识库。

## 任务要求：

1. **实体识别**：提取所有重要概念、人名、术语，创建独立页面
2. **自动链接**：使用[[双向链接]]语法连接相关概念
3. **层级结构**：
   - 每个实体一个Markdown文件
   - Frontmatter包含：title, date, tags, sources
   - 正文包含：摘要、详细说明、相关链接、待探索问题
4. **冲突处理**：如果多个来源信息矛盾，保留并标注争议点
5. **索引生成**：创建README.md作为知识库入口
"""


@dataclass(frozen=True)
class CompiledNote:
    title: str
    source_path: Path
    wiki_path: Path


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _local_date() -> str:
    return datetime.now(timezone.utc).astimezone().date().isoformat()


def _concepts_dir(wiki_dir: Path) -> Path:
    return wiki_dir / "concepts"


def _people_dir(wiki_dir: Path) -> Path:
    return wiki_dir / "people"


_EN_TOKEN_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_\-\/]{1,}\b")
_PEOPLE_EN_RE = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3}\b")
_WIKILINK_RE = re.compile(r"\[\[([^\[\]\|#]+)(?:\|[^\[\]]+)?\]\]")
_TERM_SUFFIX_RE = re.compile(
    r"[\u4e00-\u9fff]{2,20}"
    r"(?:协议|计算|传感器|平台|物联网|微控制器|节点|会话|隐私|实时性|稳定性|发布/订阅模式|发布|订阅|消息)"
)


_CJK_STOP = {
    "我们",
    "可以",
    "主要",
    "通过",
    "如果",
    "因此",
    "此外",
    "其中",
    "以及",
    "同时",
    "实现",
    "有效",
    "常见的",
    "常用的",
    "通常",
    "包括",
    "工作于",
    "运行于",
    "之上",
}

_BAD_PREFIXES = (
    "以及",
    "同时",
    "此外",
    "这些",
    "这种",
    "一种",
    "一个",
    "本地",
    "传统",
    "广泛",
    "有效",
    "就近",
    "无需",
)

_BAD_CONTAINS = (
    "包括",
    "通常",
    "通过",
    "实现",
    "成为",
    "提升",
    "依靠",
    "将",
    "可",
    "能",
    "上传",
    "基于",
    "到",
)


def _canonical_title(title: str) -> str:
    """
    Canonicalize an entity title so that [[...]] matches the filename stem in Obsidian.
    Example: TCP/IP -> TCP_IP
    """
    return Path(title_to_filename(title)).stem


def _extract_entities(text: str) -> tuple[set[str], set[str]]:
    """
    Heuristic entity extraction.
    - concepts: frequent CJK tokens + English technical tokens
    - people: simple 'Firstname Lastname' patterns (English)
    """
    concepts: set[str] = set()
    people: set[str] = set()

    # People (English names)
    for m in _PEOPLE_EN_RE.finditer(text):
        people.add(m.group(0).strip())

    # Concepts (English/abbr tokens)
    en = [m.group(0) for m in _EN_TOKEN_RE.finditer(text)]
    for tok in en:
        tok = tok.strip().strip(".,;:()[]{}")
        if 2 <= len(tok) <= 32:
            concepts.add(_canonical_title(tok))

    # Concepts (explicit wikilinks if any)
    for m in _WIKILINK_RE.finditer(text):
        t = m.group(1).strip()
        if t:
            concepts.add(_canonical_title(t))

    # Concepts (CJK terms with meaningful suffixes)
    for m in _TERM_SUFFIX_RE.finditer(text):
        t = m.group(0).strip()
        if 2 <= len(t) <= 20:
            concepts.add(t)

    # Concepts (enumerations like “包括A、B、C和D”)
    for line in text.splitlines():
        if "包括" not in line:
            continue
        after = line.split("包括", 1)[1]
        after = re.split(r"[。；;.!?]", after)[0]
        parts = re.split(r"[、，,和及/ ]+", after)
        for p in parts:
            p = p.strip()
            if 2 <= len(p) <= 20:
                concepts.add(p)

    concepts = {t for t in concepts if t and t not in _CJK_STOP}
    concepts = {t for t in concepts if not (len(t) <= 2 and all("\u4e00" <= ch <= "\u9fff" for ch in t))}

    # Filter out sentence fragments
    filtered: set[str] = set()
    for t in concepts:
        tt = t.strip()
        if not tt:
            continue
        # Normalize publish/subscribe mode phrase
        if ("发布" in tt) and ("订阅" in tt) and ("模式" in tt):
            tt = "发布_订阅模式"
        if any(tt.startswith(p) for p in _BAD_PREFIXES):
            continue
        if any(x in tt for x in _BAD_CONTAINS):
            continue
        if tt.startswith("的") or tt.endswith("的"):
            continue
        if tt.startswith("并"):
            continue
        # avoid very long CJK phrases
        if all("\u4e00" <= ch <= "\u9fff" for ch in tt) and len(tt) > 10:
            continue
        filtered.add(tt)

    concepts = filtered

    return concepts, people


def _wikify(text: str, link_targets: set[str]) -> str:
    # Replace occurrences with [[...]] (best-effort; avoid nesting)
    out = text
    for t in sorted(link_targets, key=len, reverse=True):
        if not t or len(t) < 2:
            continue
        out = out.replace(f"[[{t}]]", t)
        out = out.replace(t, f"[[{t}]]")
        if "_" in t:
            out = out.replace(t.replace("_", "/"), f"[[{t}]]")
    return out


def _make_entity_page(
    *,
    title: str,
    date: str,
    tags: list[str],
    sources: list[str],
    summary: str,
    detail: str,
    related: list[str],
) -> str:
    safe_title = title.replace('"', '\\"')
    fm = "\n".join(
        [
            "---",
            f'title: "{safe_title}"',
            f"date: {date}",
            "tags: [" + ", ".join(f'"{t}"' for t in tags) + "]",
            "sources: [" + ", ".join(f'"{s}"' for s in sources) + "]",
            "---",
            "",
        ]
    )
    related_block = "\n".join([f"- [[{x}]]" for x in related]) if related else ""
    return (
        fm
        + f"# {title}\n\n"
        + "## 摘要\n"
        + (summary.strip() + "\n\n" if summary.strip() else "（待补充）\n\n")
        + "## 详细说明\n"
        + (detail.strip() + "\n\n" if detail.strip() else "（待补充）\n\n")
        + "## 相关概念\n"
        + (related_block + "\n\n" if related_block else "（待补充）\n\n")
        + "## 待探索\n"
        + "- [ ] （待补充）\n"
    )


def compile_raw_to_wiki(cfg: Config) -> list[CompiledNote]:
    cfg.wiki_dir.mkdir(parents=True, exist_ok=True)
    (cfg.wiki_dir / "index").mkdir(parents=True, exist_ok=True)

    raw_docs = load_raw_docs(cfg.raw_dir)
    concepts_dir = _concepts_dir(cfg.wiki_dir)
    people_dir = _people_dir(cfg.wiki_dir)
    concepts_dir.mkdir(parents=True, exist_ok=True)
    people_dir.mkdir(parents=True, exist_ok=True)

    compiled: list[CompiledNote] = []

    # 1) gather entities per source (include doc titles as top-level entities)
    per_source_concepts: dict[str, set[str]] = {}
    per_source_people: dict[str, set[str]] = {}
    all_concepts: set[str] = set()
    all_people: set[str] = set()

    for doc in raw_docs:
        concepts, people = _extract_entities(doc.text)
        src = doc.path.name
        concepts.add(_canonical_title(doc.path.stem))
        per_source_concepts[src] = concepts
        per_source_people[src] = people
        all_concepts |= concepts
        all_people |= people

    # 2) build reverse index: entity -> sources
    concept_sources: dict[str, list[str]] = defaultdict(list)
    people_sources: dict[str, list[str]] = defaultdict(list)
    for src, ents in per_source_concepts.items():
        for e in ents:
            concept_sources[e].append(src)
    for src, ents in per_source_people.items():
        for e in ents:
            people_sources[e].append(src)

    # 3) co-occurrence for related links
    related_map: dict[str, Counter[str]] = defaultdict(Counter)
    for src, ents in per_source_concepts.items():
        for a in ents:
            for b in ents:
                if a != b:
                    related_map[a][b] += 1

    date = _local_date()

    # Cleanup: remove previous auto-generated concept/person pages not in new set
    _cleanup_autogen(concepts_dir, keep_titles=all_concepts)
    _cleanup_autogen(people_dir, keep_titles=all_people)

    # 4) write concept pages
    for concept in sorted(all_concepts, key=lambda x: (0 if concept_sources.get(x) else 1, len(x), x)):
        sources = sorted(set(concept_sources.get(concept, [])))
        if not sources:
            continue

        # summary/detail: take a few lines from first matching source doc
        summary = ""
        detail_parts: list[str] = []
        for doc in raw_docs:
            if doc.path.name not in sources:
                continue
            # Match either canonical (for EN) or original occurrences
            if concept in doc.text or concept.replace("_", "/") in doc.text:
                snippet = doc.text.strip().splitlines()
                snippet = [s.strip() for s in snippet if s.strip()]
                if snippet and not summary:
                    summary = snippet[0][:200]
                # pick up to 3 lines containing the concept
                for ln in snippet:
                    if concept in ln or concept.replace("_", "/") in ln:
                        detail_parts.append("- " + ln[:300])
                    if len(detail_parts) >= 5:
                        break
            if len(detail_parts) >= 5 and summary:
                break

        related = [x for x, _ in related_map.get(concept, Counter()).most_common(8)]
        related = [r for r in related if r in all_concepts and r != concept]

        detail = "\n".join(detail_parts)
        link_targets = set(related) | {concept}
        summary = _wikify(summary, link_targets) if summary else summary
        detail = _wikify(detail, link_targets) if detail else detail

        out_path = concepts_dir / title_to_filename(concept)
        md = _make_entity_page(
            title=concept,
            date=date,
            tags=[],
            sources=sources,
            summary=summary,
            detail=detail,
            related=related,
        )
        ensure_parent_dir(out_path)
        out_path.write_text(md, encoding="utf-8")
        compiled.append(CompiledNote(title=concept, source_path=cfg.raw_dir, wiki_path=out_path))

    # 5) write people pages
    for person in sorted(all_people):
        sources = sorted(set(people_sources.get(person, [])))
        if not sources:
            continue
        out_path = people_dir / title_to_filename(person)
        md = _make_entity_page(
            title=person,
            date=date,
            tags=["person"],
            sources=sources,
            summary="（待补充）",
            detail="（待补充）",
            related=[],
        )
        ensure_parent_dir(out_path)
        out_path.write_text(md, encoding="utf-8")
        compiled.append(CompiledNote(title=person, source_path=cfg.raw_dir, wiki_path=out_path))

    _write_wiki_readme(cfg, compiled, concepts_dir=concepts_dir, people_dir=people_dir)
    _write_tags_index(cfg)
    return compiled


def _cleanup_autogen(dir_path: Path, *, keep_titles: set[str]) -> None:
    """
    Remove old auto-generated entity pages that are clearly machine-generated by this compiler.
    This avoids accumulating junk pages from earlier extraction heuristics.
    """
    if not dir_path.exists():
        return
    for p in dir_path.glob("*.md"):
        if not p.is_file():
            continue
        if p.stem in keep_titles:
            continue
        try:
            txt = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            txt = p.read_text(encoding="utf-8", errors="replace")
        # Heuristic signature of our generated pages
        if "sources:" in txt and "## 待探索" in txt and txt.lstrip().startswith("---"):
            try:
                p.unlink()
            except Exception:
                pass


def _write_wiki_readme(cfg: Config, compiled: list[CompiledNote], *, concepts_dir: Path, people_dir: Path) -> None:
    readme = cfg.wiki_dir / "README.md"
    lines: list[str] = []
    lines.append("# Wiki")
    lines.append("")
    lines.append(f"自动生成时间：{_utc_now_iso()}")
    lines.append("")
    lines.append("## 入口")
    lines.append("")
    lines.append("- `concepts/`：概念实体页（编译输出）")
    lines.append("- `people/`：人物页（编译输出）")
    lines.append("- `index/`：自动索引（tags 等）")
    lines.append("")

    concept_files = sorted([p for p in concepts_dir.glob("*.md") if p.is_file()])
    people_files = sorted([p for p in people_dir.glob("*.md") if p.is_file()])

    lines.append("## 概念（concepts）")
    lines.append("")
    if concept_files:
        for p in concept_files:
            rel = p.relative_to(cfg.wiki_dir).as_posix()
            lines.append(f"- [[{filename_to_title(p)}]] (`{rel}`)")
    else:
        lines.append("（暂无：请先在 `raw/` 放入资料后运行 `python app.py compile`）")
    lines.append("")

    lines.append("## 人物（people）")
    lines.append("")
    if people_files:
        for p in people_files:
            rel = p.relative_to(cfg.wiki_dir).as_posix()
            lines.append(f"- [[{filename_to_title(p)}]] (`{rel}`)")
    else:
        lines.append("（暂无）")
    lines.append("")

    readme.write_text("\n".join(lines), encoding="utf-8")


def _write_tags_index(cfg: Config) -> None:
    # Placeholder: later you can extract tags from frontmatter or '#tag' tokens.
    out = cfg.wiki_dir / "index" / "tags.json"
    payload = {
        "generated_at": _utc_now_iso(),
        "tags": {},
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

