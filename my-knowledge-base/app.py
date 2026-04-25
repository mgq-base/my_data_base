from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.compiler import compile_raw_to_wiki
from src.config import Config
from src.linter import lint_wiki
from src.query_engine import run_query_session


def _configure_utf8_stdio() -> None:
    # On Windows, console encoding may not be UTF-8; reconfigure when possible.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
        except Exception:
            pass


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="karpathy-kb",
        description="Raw → Wiki → Lint/Query sessions (minimal scaffold).",
    )
    p.add_argument(
        "--root",
        default=None,
        help="Knowledge base root dir (default: directory containing this app.py).",
    )

    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compile", help="Compile raw docs into wiki (sync into wiki/notes + index).")
    c.add_argument("--raw", default=None, help="Override raw dir (default: <root>/raw).")
    c.add_argument("--wiki", default=None, help="Override wiki dir (default: <root>/wiki).")

    l = sub.add_parser("lint", help="Check wiki health (deadlinks/orphans) and write a report.")
    l.add_argument("--wiki", default=None, help="Override wiki dir (default: <root>/wiki).")
    l.add_argument("--report", default=None, help="Report markdown path (default: <wiki>/_健康检查报告.md).")

    q = sub.add_parser("query", help="Search wiki and archive the session JSON into outputs/sessions/.")
    q.add_argument("question", help="Query text.")
    q.add_argument("--wiki", default=None, help="Override wiki dir (default: <root>/wiki).")
    q.add_argument("--outputs", default=None, help="Override outputs dir (default: <root>/outputs).")
    q.add_argument("--topk", type=int, default=5, help="Max results (default: 5).")
    q.add_argument(
        "--long",
        action="store_true",
        help="Enable long-context answering (retrieve docs, build context, optionally call LLM).",
    )
    q.add_argument("--max-pages", type=int, default=8, help="Max pages to include in long context (default: 8).")
    q.add_argument("--max-chars", type=int, default=35000, help="Max context characters (default: 35000).")
    q.add_argument(
        "--full-wiki",
        action="store_true",
        help="Long-context mode: load (almost) the entire wiki into context and ask LLM to answer with FILE citations.",
    )
    q.add_argument(
        "--llm",
        action="store_true",
        help="Use LLM for answering (requires env KB_LLM_PROVIDER/API_KEY, optional KB_LLM_BASE_URL/KB_LLM_MODEL).",
    )

    sub.add_parser("paths", help="Print resolved raw/wiki/outputs paths and exit.")

    return p


def _make_cfg(args: argparse.Namespace) -> Config:
    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parent
    cfg = Config.load(root_dir=root)

    # Per-command overrides (keep it explicit and predictable)
    raw = getattr(args, "raw", None)
    wiki = getattr(args, "wiki", None)
    outputs = getattr(args, "outputs", None)

    if raw is not None:
        cfg = Config(
            root_dir=cfg.root_dir,
            raw_dir=Path(raw).resolve(),
            wiki_dir=cfg.wiki_dir,
            outputs_dir=cfg.outputs_dir,
            llm_provider=cfg.llm_provider,
            llm_api_key=cfg.llm_api_key,
            llm_base_url=cfg.llm_base_url,
            llm_model=cfg.llm_model,
        )
    if wiki is not None:
        cfg = Config(
            root_dir=cfg.root_dir,
            raw_dir=cfg.raw_dir,
            wiki_dir=Path(wiki).resolve(),
            outputs_dir=cfg.outputs_dir,
            llm_provider=cfg.llm_provider,
            llm_api_key=cfg.llm_api_key,
            llm_base_url=cfg.llm_base_url,
            llm_model=cfg.llm_model,
        )
    if outputs is not None:
        cfg = Config(
            root_dir=cfg.root_dir,
            raw_dir=cfg.raw_dir,
            wiki_dir=cfg.wiki_dir,
            outputs_dir=Path(outputs).resolve(),
            llm_provider=cfg.llm_provider,
            llm_api_key=cfg.llm_api_key,
            llm_base_url=cfg.llm_base_url,
            llm_model=cfg.llm_model,
        )

    return cfg


def main(argv: list[str]) -> int:
    _configure_utf8_stdio()
    args = _build_parser().parse_args(argv)
    cfg = _make_cfg(args)

    # Make sure primary dirs exist (safe, idempotent)
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    cfg.wiki_dir.mkdir(parents=True, exist_ok=True)
    cfg.outputs_dir.mkdir(parents=True, exist_ok=True)

    if args.cmd == "paths":
        print(f"root: {cfg.root_dir}")
        print(f"raw: {cfg.raw_dir}")
        print(f"wiki: {cfg.wiki_dir}")
        print(f"outputs: {cfg.outputs_dir}")
        return 0

    if args.cmd == "compile":
        compile_raw_to_wiki(cfg)
        print(f"OK: compiled raw → wiki at {cfg.wiki_dir}")
        return 0

    if args.cmd == "lint":
        report = args.report or str(cfg.wiki_dir / "_健康检查报告.md")
        res = lint_wiki(cfg, report_path=report)
        print(f"OK: wrote report {res['report_path']}")
        if res["deadlinks"]:
            print(f"deadlinks: {sum(len(v) for v in res['deadlinks'].values())}")
        if res["orphans"]:
            print(f"orphans: {len(res['orphans'])}")
        return 0

    if args.cmd == "query":
        run_query_session(
            cfg,
            question=args.question,
            topk=args.topk,
            long_context=bool(args.long),
            max_pages=int(args.max_pages),
            max_chars=int(args.max_chars),
            use_llm=bool(args.llm),
            full_wiki=bool(args.full_wiki),
        )
        return 0

    raise AssertionError(f"Unhandled command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))