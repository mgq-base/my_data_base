# my-knowledge-base

一个“原始资料 → 编译知识库 → 问答归档”的个人知识库工程脚手架。

## 目录结构

```
raw/                          # Stage 1: 原始资料（用户上传）
  papers/
  notes/
  webclips/

wiki/                         # Stage 2: 编译后的知识库（生成/维护）
  README.md                   # 入口索引（自动生成）
  concepts/                   # 概念实体页面
  people/                     # 人物页面
  index/                      # 自动生成的索引
    tags.json

outputs/                      # Stage 5: 问答输出归档
  sessions/                   # 对话历史（jsonl）

src/
  __init__.py
  config.py                   # 配置（路径、可选 API Key 等）
  ingest.py                   # 文档加载与预处理
  compiler.py                 # 核心：把 raw → wiki 的编译器（最小可用版）
  query_engine.py             # 基于 wiki 的检索式问答（最小可用版）
  linter.py                   # 健康检查：死链/孤立页（最小可用版）
  obsidian_compat.py          # Obsidian 兼容：文件名/标题映射

app.py                        # 主程序入口（CLI）
```

## 快速开始（CLI）

- 编译（把 `raw/` 里的文本同步为 `wiki/notes/*.md`，并生成/更新 `wiki/README.md`）

```bash
python app.py compile
```

- 健康检查（死链/孤立页 → 输出 `wiki/_健康检查报告.md`）

```bash
python app.py lint
```

- 查询（在 `wiki/` 下做关键词检索，并把结果归档到 `outputs/sessions/`）

```bash
python app.py query "MQTT QoS"
```

## 说明

当前实现以“可运行的脚手架”为目标：先把流程打通（raw → wiki → lint/query → outputs）。
后续你可以把 `src/compiler.py` 中的“规则编译”替换为真正的 LLM 编译（按实体、概念、人物等拆页并自动建索引）。

