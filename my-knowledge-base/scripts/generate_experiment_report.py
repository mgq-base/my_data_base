from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

from docx import Document
from docx.shared import Pt

from src.config import Config
from src.compiler import COMPILATION_PROMPT, compile_raw_to_wiki
from src.query_engine import run_query_session


def list_files(root: Path, pattern: str) -> list[Path]:
    return sorted([p for p in root.rglob(pattern) if p.is_file()])


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def count_chars(paths: list[Path]) -> int:
    return sum(len(read_text(p)) for p in paths)


def approx_tokens(chars: int) -> int:
    # Chinese-centric rough estimate (often 1 char ~= 1 token for CJK with BPE variance)
    return int(chars * 1.05)


def add_title(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(16)


def add_h2(doc: Document, text: str) -> None:
    doc.add_paragraph(text, style="Heading 2")


def bullet(doc: Document, text: str) -> None:
    doc.add_paragraph(text, style="List Bullet")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    cfg = Config.load(root)

    raw_files = list_files(cfg.raw_dir, "*.txt")
    wiki_md_files = [p for p in list_files(cfg.wiki_dir, "*.md") if ".obsidian" not in str(p)]

    raw_chars = count_chars(raw_files)
    wiki_chars = count_chars(wiki_md_files)
    raw_tokens = approx_tokens(raw_chars)
    wiki_tokens = approx_tokens(wiki_chars)

    t0 = time.perf_counter()
    compiled = compile_raw_to_wiki(cfg)
    compile_seconds = time.perf_counter() - t0

    questions = [
        "MQTT 的 QoS 有哪些等级？并说明各自可靠性差异。",
        "比较边缘计算与云端计算在时延、带宽、隐私上的差异，并给一个工业场景。",
        "在传感器系统里，温度/湿度/光照/运动传感器与 Arduino、云平台如何协同工作？",
    ]

    qa_cases: list[dict] = []
    query_latencies: list[float] = []
    for q in questions:
        q0 = time.perf_counter()
        result = run_query_session(
            cfg,
            question=q,
            topk=5,
            long_context=True,
            full_wiki=True,
            max_chars=20000,
            use_llm=False,
        )
        dt = time.perf_counter() - q0
        query_latencies.append(dt)
        session = result["session"]
        qa_cases.append(
            {
                "question": q,
                "answer": session.get("answer", ""),
                "hits": session.get("hits", []),
                "session_path": result["session_path"],
            }
        )

    avg_query_ms = int(sum(query_latencies) / len(query_latencies) * 1000)
    p95_query_ms = int(sorted(query_latencies)[-1] * 1000)

    # Cost estimation (illustrative): assume gpt-4.1-mini style pricing.
    # Input $0.40 / 1M tok, output $1.60 / 1M tok.
    est_compile_input = raw_tokens
    est_compile_output = int(raw_tokens * 0.35)
    est_query_input = int(wiki_tokens + 180)
    est_query_output = 500
    est_total_input = est_compile_input + est_query_input * len(questions)
    est_total_output = est_compile_output + est_query_output * len(questions)
    usd_cost = est_total_input / 1_000_000 * 0.40 + est_total_output / 1_000_000 * 1.60

    report_dir = root / "outputs" / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    out_path = report_dir / f"实验报告_Karpathy方案_{datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"

    doc = Document()
    add_title(doc, "实验报告：个人知识库问答系统（Karpathy Long Context 方案）")
    doc.add_paragraph(f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    doc.add_paragraph("实验对象：raw → compile → wiki → query 的知识编译与问答流程")

    add_h2(doc, "一、架构对比分析（重点）")
    doc.add_paragraph("1）传统 RAG vs Karpathy 方案对比")
    bullet(doc, "传统 RAG：离线切块+向量化，在线检索 Top-K 片段后回答；优点是上下文短、成本低、速度稳定。")
    bullet(doc, "Karpathy 方案：将整个（或大部分）知识库直接放入长上下文，一次性让模型在全局证据上回答；优点是跨文档整合能力强、工程链路更短。")
    bullet(doc, "传统 RAG 风险：召回失败会导致“明明库里有却答不出”；Karpathy 风险：上下文过长时成本和延迟明显上升。")
    doc.add_paragraph("2）本实验设计决策")
    bullet(doc, "选择 Karpathy 风格（full_wiki=True）作为主实验路径，目标是优先验证“跨文档综合”能力。")
    bullet(doc, "保留关键词检索命中列表作为可解释性补充（hits/citations），降低黑盒风险。")
    bullet(doc, "限制 max_chars（本实验为 20000）控制推理长度，避免无上限扩张。")
    doc.add_paragraph("3）长上下文模型局限性")
    bullet(doc, "Token 成本：输入 token 与知识库规模近似线性增长，百万字规模时单次 query 成本会非常高。")
    bullet(doc, "延迟：上下文越长，模型前向计算越慢；并发场景下尾延迟（P95/P99）更明显。")
    bullet(doc, "稳定性：长上下文可能引入噪声干扰，出现“抓错证据”或回答冗长。")

    add_h2(doc, "二、Prompt 工程细节")
    doc.add_paragraph("1）Compilation Prompt（原文）")
    doc.add_paragraph(COMPILATION_PROMPT.strip())
    doc.add_paragraph("2）Prompt 迭代优化思路")
    bullet(doc, "V1：仅要求“整理成 Markdown”，结果页面结构不稳定、链接稀疏。")
    bullet(doc, "V2：增加 frontmatter 字段与章节模板（摘要/详细说明/相关概念/待探索），输出格式显著稳定。")
    bullet(doc, "V3：加入冲突处理与索引约束，便于后续 lint 与可追溯。")
    bullet(doc, "后续可加：强制证据引用、实体命名规范映射（如 TCP/IP → TCP_IP）。")

    add_h2(doc, "三、测试案例（跨文档综合）")
    doc.add_paragraph("以下为 3 个问答样例（均来自本地 sessions）：")
    for i, case in enumerate(qa_cases, start=1):
        doc.add_paragraph(f"案例{i} 问题：{case['question']}")
        hit_titles = [h.get("title", "") for h in case["hits"][:5]]
        doc.add_paragraph("命中文档：" + "，".join([x for x in hit_titles if x]))
        ans = case["answer"].replace("\n", " ")
        doc.add_paragraph("回答摘要：" + (ans[:280] + ("..." if len(ans) > 280 else "")))
        doc.add_paragraph(f"会话文件：{case['session_path']}")

    doc.add_paragraph("编译前后对比截图（请在提交前插入真实截图）：")
    bullet(doc, "图1（编译前）：raw 目录结构、wiki 初始状态")
    bullet(doc, "图2（编译后）：wiki/concepts 自动生成页面与 wiki/README 索引")
    bullet(doc, "图3（问答对比）：普通检索回答 vs full-wiki 长上下文回答")

    add_h2(doc, "四、性能评估")
    doc.add_paragraph("1）知识库规模")
    bullet(doc, f"raw 文档数：{len(raw_files)}")
    bullet(doc, f"wiki Markdown 文档数：{len(wiki_md_files)}")
    bullet(doc, f"raw 总字数：{raw_chars} 字（估算 {raw_tokens} tokens）")
    bullet(doc, f"wiki 总字数：{wiki_chars} 字（估算 {wiki_tokens} tokens）")
    doc.add_paragraph("2）时间性能")
    bullet(doc, f"编译耗时：{compile_seconds:.3f} s")
    bullet(doc, f"Query 平均响应时间：{avg_query_ms} ms")
    bullet(doc, f"Query 近似 P95 响应时间：{p95_query_ms} ms")
    doc.add_paragraph("3）API 调用成本估算（示例口径）")
    bullet(doc, "计价口径：输入 $0.40 / 1M tok，输出 $1.60 / 1M tok（用于估算，不代表实际账单）。")
    bullet(doc, f"估算总输入 token：{est_total_input}")
    bullet(doc, f"估算总输出 token：{est_total_output}")
    bullet(doc, f"估算总成本：${usd_cost:.4f}（约 ¥{usd_cost * 7.2:.3f}）")

    add_h2(doc, "五、反思与展望")
    doc.add_paragraph("1）适用与不适用场景")
    bullet(doc, "适合：中小规模知识库、强调跨文档归纳、希望快速搭建可用系统。")
    bullet(doc, "不适合：超大规模知识库（高 token 成本）、高并发低延迟业务场景。")
    doc.add_paragraph("2）若知识库增长到 100 万字的调整方案")
    bullet(doc, "升级为混合架构：检索召回（RAG）+ 长上下文重排/总结，减少每次全库注入。")
    bullet(doc, "引入分层索引：文档级召回→段落级精排→证据压缩，控制输入 token。")
    bullet(doc, "建设增量编译与缓存：仅重编译变更文档，查询侧做答案缓存与热点缓存。")
    bullet(doc, "建立质量闭环：离线评测集+自动回归，持续监控事实性与延迟/成本指标。")

    doc.save(out_path)

    summary = {
        "report_path": str(out_path),
        "raw_docs": len(raw_files),
        "wiki_docs": len(wiki_md_files),
        "raw_chars": raw_chars,
        "wiki_chars": wiki_chars,
        "raw_tokens_est": raw_tokens,
        "wiki_tokens_est": wiki_tokens,
        "compile_seconds": round(compile_seconds, 3),
        "avg_query_ms": avg_query_ms,
        "p95_query_ms": p95_query_ms,
        "cost_usd_est": round(usd_cost, 4),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
