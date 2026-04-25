from __future__ import annotations

import json
import re
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .config import Config


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


@dataclass(frozen=True)
class SearchHit:
    path: str
    title: str
    score: float
    snippet: str


def _iter_wiki_md_files(wiki_dir: Path) -> list[Path]:
    files: list[Path] = []
    for p in sorted(wiki_dir.rglob("*.md")):
        if not p.is_file():
            continue
        if ".obsidian" in p.parts:
            continue
        # Skip generated indexes / reports by default
        if "index" in p.parts:
            continue
        if p.stem == "README":
            continue
        if p.name.startswith("_"):
            continue
        files.append(p)
    return files


_TOKEN_RE = re.compile(r"[0-9A-Za-z_]+|[\u4e00-\u9fff]+")


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


def _is_cjk(char: str) -> bool:
    return "\u4e00" <= char <= "\u9fff"


def _cjk_ngrams(s: str, n: int = 2) -> list[str]:
    s = "".join(ch for ch in s if _is_cjk(ch))
    if len(s) <= n:
        return [s] if s else []
    return [s[i : i + n] for i in range(0, len(s) - n + 1)]


def _extract_terms(query: str) -> list[str]:
    q = _normalize(query).strip()
    if not q:
        return []

    parts = _TOKEN_RE.findall(q)
    terms: list[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # English-like tokens: keep length>=2 to reduce noise
        if all(("a" <= ch <= "z") or ("0" <= ch <= "9") or ch == "_" for ch in p):
            if len(p) >= 2:
                terms.append(p)
            continue

        # CJK tokens: keep token itself + 2-grams for better recall
        if any(_is_cjk(ch) for ch in p):
            if len(p) >= 2:
                terms.append(p)
            terms.extend([g for g in _cjk_ngrams(p, n=2) if len(g) >= 2])

    # de-dup while preserving order
    seen: set[str] = set()
    out: list[str] = []
    for t in terms:
        if t not in seen:
            out.append(t)
            seen.add(t)
    return out


def _simple_search(wiki_dir: Path, query: str, topk: int) -> list[SearchHit]:
    q_norm = _normalize(query).strip()
    if not q_norm:
        return []

    terms = _extract_terms(query)
    # Fall back to the whole normalized query if tokenization produced nothing.
    if not terms:
        terms = [q_norm]

    hits: list[SearchHit] = []
    for p in _iter_wiki_md_files(wiki_dir):
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = p.read_text(encoding="utf-8", errors="replace")

        tl = _normalize(text)

        # Score by term hits + slight boost for earlier occurrences.
        term_matches: list[tuple[int, str]] = []
        total = 0
        for t in terms:
            i = tl.find(t)
            if i >= 0:
                term_matches.append((i, t))
                total += 1

        if total == 0:
            continue

        first_idx, first_term = min(term_matches, key=lambda x: x[0])
        start = max(0, first_idx - 80)
        end = min(len(text), first_idx + 160)
        snippet = text[start:end].replace("\n", " ").strip()

        # score: more matched terms is better; earlier match is better
        score = float(total) + (1.0 / (1.0 + first_idx))
        hits.append(
            SearchHit(
                path=str(p),
                title=p.stem,
                score=score,
                snippet=snippet,
            )
        )

    hits.sort(key=lambda h: h.score, reverse=True)
    return hits[: max(1, topk)]


def _draft_answer(question: str, hits: list[SearchHit]) -> str:
    if not hits:
        return f"未在 wiki 中检索到与「{question}」直接匹配的内容。你可以先运行 `python app.py compile` 或补充更多资料到 raw/。"
    best = hits[0]
    rel = best.title
    return f"基于当前 wiki 的关键词检索，最相关页面是 [[{rel}]]。片段：{best.snippet}"


class KarpathyKnowledgeBase:
    """
    Long-context KB: load (almost) the entire wiki into one context string and ask an LLM
    to answer ONLY based on that provided context.
    """

    def __init__(self, wiki_dir: str | Path = "wiki/", *, root_dir: Path | None = None, max_chars: int = 120000):
        self.wiki_dir = Path(wiki_dir)
        self.root_dir = root_dir
        self.max_chars = max_chars
        self.context, self.files = self._load_wiki()

    def _iter_files(self) -> list[Path]:
        wiki_dir = self.wiki_dir
        files: list[Path] = []
        for p in sorted(wiki_dir.rglob("*.md")):
            if not p.is_file():
                continue
            if ".obsidian" in p.parts:
                continue
            if "index" in p.parts:
                continue
            if p.stem == "README":
                continue
            if p.name.startswith("_"):
                continue
            files.append(p)
        return files

    def _load_wiki(self) -> tuple[str, list[dict]]:
        wiki_files = self._iter_files()
        full_context: list[str] = []
        files_meta: list[dict] = []
        used = 0

        for f in wiki_files:
            try:
                txt = f.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                txt = f.read_text(encoding="utf-8", errors="replace")

            rel = f.as_posix()
            if self.root_dir:
                try:
                    rel = f.relative_to(self.root_dir).as_posix()
                except Exception:
                    rel = f.as_posix()

            block = f"\n---\nFILE: {rel}\n---\n{txt}"
            budget = self.max_chars - used
            if budget <= 0:
                break
            if len(block) > budget:
                block = block[:budget]
            full_context.append(block)
            used += len(block)
            files_meta.append({"file": rel, "chars": len(txt)})

            if used >= self.max_chars:
                break

        return "\n".join(full_context), files_meta

    def query(self, cfg: Config, question: str, chat_history: list[dict] | None = None, *, max_tokens: int = 4000) -> str | None:
        """
        Call an OpenAI-compatible LLM with the entire wiki context.
        """
        system_prompt = (
            "你是一个基于个人知识库的AI助手。\n"
            "你拥有以下知识库的全部内容（由用户提供的Markdown文件组成）。\n"
            "请仅基于这些材料回答问题，如果知识库中没有相关信息，请明确说明。\n"
            "回答时引用具体文件来源（用 FILE: <path> 的形式）。"
        )

        messages: list[dict] = [{"role": "system", "content": system_prompt + "\n\n知识库内容：\n" + self.context}]
        if chat_history:
            messages.extend(chat_history)
        messages.append({"role": "user", "content": question})

        return _llm_chat(cfg, messages=messages, max_tokens=max_tokens)


def run_query_session(
    cfg: Config,
    question: str,
    topk: int = 5,
    *,
    long_context: bool = False,
    max_pages: int = 8,
    max_chars: int = 35000,
    use_llm: bool = False,
    full_wiki: bool = False,
) -> dict:
    cfg.outputs_dir.mkdir(parents=True, exist_ok=True)
    sessions_dir = cfg.outputs_dir / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)

    hits = _simple_search(cfg.wiki_dir, question, topk=topk)
    hits = _dedupe_hits(hits, root_dir=cfg.root_dir)

    context = None
    citations: list[dict] = []
    if long_context and hits and not full_wiki:
        context, citations = _build_long_context(
            cfg=cfg,
            hits=hits,
            question=question,
            max_pages=max_pages,
            max_chars=max_chars,
        )

    answer = _draft_answer(question, hits)
    if long_context:
        if use_llm:
            if full_wiki:
                kb = KarpathyKnowledgeBase(cfg.wiki_dir, root_dir=cfg.root_dir, max_chars=max_chars)
                llm_answer = kb.query(cfg, question=question, chat_history=None, max_tokens=4000)
                if llm_answer:
                    answer = llm_answer
                    context = kb.context
                    citations = kb.files
            else:
                llm_answer = _answer_with_llm(cfg, question=question, context=context or "", citations=citations)
                if llm_answer:
                    answer = llm_answer
        else:
            if full_wiki:
                kb = KarpathyKnowledgeBase(cfg.wiki_dir, root_dir=cfg.root_dir, max_chars=max_chars)
                context = kb.context
                citations = kb.files
            answer = _extractive_long_answer(question, context or "", citations)

    session = {
        "created_at": _utc_now_iso(),
        "question": question,
        "topk": topk,
        "hits": [h.__dict__ for h in hits],
        "answer": answer,
        "long_context": context,
        "citations": citations,
        "mode": {
            "long_context": long_context,
            "use_llm": use_llm,
            "max_pages": max_pages,
            "max_chars": max_chars,
            "full_wiki": full_wiki,
        },
    }

    ts = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d-%H%M%S")
    out_path = sessions_dir / f"{ts}.json"
    out_path.write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")

    print(answer)
    if hits:
        print("\nTop hits:")
        for h in hits:
            rel = Path(h.path).relative_to(cfg.root_dir).as_posix()
            print(f"- {h.title} ({rel})")
    else:
        print("\nNo hits.")

    return {"session_path": str(out_path), "session": session}


def _dedupe_hits(hits: list[SearchHit], *, root_dir: Path) -> list[SearchHit]:
    """
    If the same title exists in multiple places (e.g. wiki/ and wiki/notes/),
    keep the one outside wiki/notes/ when possible.
    """
    chosen: dict[str, SearchHit] = {}
    for h in hits:
        title = h.title
        prev = chosen.get(title)
        if prev is None:
            chosen[title] = h
            continue
        # Prefer non-notes path
        prev_p = Path(prev.path)
        curr_p = Path(h.path)
        prev_is_notes = "notes" in prev_p.parts
        curr_is_notes = "notes" in curr_p.parts
        if prev_is_notes and not curr_is_notes:
            chosen[title] = h
        else:
            # Otherwise keep higher score
            if h.score > prev.score:
                chosen[title] = h
    # Preserve original rank order as much as possible
    out: list[SearchHit] = []
    seen: set[str] = set()
    for h in hits:
        if h.title in seen:
            continue
        if chosen.get(h.title) is h:
            out.append(h)
            seen.add(h.title)
    return out


def _build_long_context(
    *,
    cfg: Config,
    hits: list[SearchHit],
    question: str,
    max_pages: int,
    max_chars: int,
) -> tuple[str, list[dict]]:
    # Include full pages (or as much as possible) with explicit document boundaries.
    selected = hits[: max(1, max_pages)]
    chunks: list[str] = []
    citations: list[dict] = []
    used = 0

    header = f"QUESTION: {question}\n"
    header += "You are given a set of wiki documents. Answer ONLY using them.\n"
    header += "If the documents don't contain the answer, say you don't know.\n\n"
    chunks.append(header)
    used += len(header)

    for i, h in enumerate(selected, start=1):
        p = Path(h.path)
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = p.read_text(encoding="utf-8", errors="replace")

        rel = p.relative_to(cfg.root_dir).as_posix()
        doc_header = f"[DOC {i}] title={h.title} path={rel}\n"
        doc_footer = f"\n[END DOC {i}]\n\n"
        budget = max_chars - used - len(doc_header) - len(doc_footer)
        if budget <= 0:
            break

        doc_text = text.strip()
        if len(doc_text) > budget:
            doc_text = doc_text[:budget]

        chunk = doc_header + doc_text + doc_footer
        chunks.append(chunk)
        used += len(chunk)
        citations.append({"doc": i, "title": h.title, "path": rel})

        if used >= max_chars:
            break

    return "".join(chunks), citations


def _extractive_long_answer(question: str, context: str, citations: list[dict]) -> str:
    # Simple fallback: find a few lines that contain any query terms.
    terms = _extract_terms(question)
    if not terms:
        terms = [_normalize(question)]

    lines = []
    for ln in context.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("QUESTION:"):
            continue
        if s.startswith("[DOC ") or s.startswith("[END DOC"):
            continue
        if s.startswith("You are given"):
            continue
        lines.append(s)
    scored: list[tuple[int, str]] = []
    for ln in lines:
        nln = _normalize(ln)
        score = sum(1 for t in terms if t and t in nln)
        if score > 0:
            scored.append((score, ln))

    scored.sort(key=lambda x: x[0], reverse=True)
    picked = [ln for _, ln in scored[:8]]
    if not picked:
        return f"在当前长上下文中未找到与「{question}」相关的直接证据片段（可能需要更多资料或更具体的关键词）。"

    cite_hint = ""
    if citations:
        labels: list[str] = []
        for c in citations[:5]:
            if "title" in c:
                labels.append(f"[[{c['title']}]]")
            elif "file" in c:
                labels.append(f"`{c['file']}`")
        if labels:
            cite_hint = "可参考：" + "，".join(labels)
    return "根据知识库文档片段抽取：\n- " + "\n- ".join(picked[:6]) + (("\n" + cite_hint) if cite_hint else "")


def _answer_with_llm(cfg: Config, *, question: str, context: str, citations: list[dict]) -> str | None:
    # Optional OpenAI-compatible Chat Completions. Works with many providers via base_url.
    provider = (cfg.llm_provider or "").strip().lower()
    api_key = (cfg.llm_api_key or "").strip()
    if not provider or not api_key:
        return None

    base = (cfg.llm_base_url or "").strip()
    model = (cfg.llm_model or "").strip()

    # Defaults for an OpenAI-compatible endpoint.
    if not base:
        if provider in {"openai", "oai"}:
            base = "https://api.openai.com"
    if not model:
        model = "gpt-4.1-mini"

    if not base:
        return None

    url = base.rstrip("/") + "/v1/chat/completions"

    system = (
        "You are a careful assistant. Answer in Chinese.\n"
        "Use ONLY the provided documents. If missing, say you don't know.\n"
        "When referencing facts, cite like [DOC i].\n"
    )
    user = context + "\n\nNow answer the QUESTION above.\n"

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.2,
    }

    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
        return None

    try:
        obj = json.loads(raw)
        return obj["choices"][0]["message"]["content"].strip()
    except Exception:
        return None


def _llm_chat(cfg: Config, *, messages: list[dict], max_tokens: int = 4000) -> str | None:
    """
    OpenAI-compatible chat-completions wrapper for arbitrary messages.
    """
    provider = (cfg.llm_provider or "").strip().lower()
    api_key = (cfg.llm_api_key or "").strip()
    if not provider or not api_key:
        return None

    base = (cfg.llm_base_url or "").strip()
    model = (cfg.llm_model or "").strip()

    if not base:
        if provider in {"openai", "oai"}:
            base = "https://api.openai.com"
    if not model:
        model = "gpt-4.1-mini"
    if not base:
        return None

    url = base.rstrip("/") + "/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": max_tokens,
    }

    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")

    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
        return None

    try:
        obj = json.loads(raw)
        return obj["choices"][0]["message"]["content"].strip()
    except Exception:
        return None

