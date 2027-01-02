<h1 align="center"><a href="https://oxwwxo.github.io/cs408-rag/"><img src="docs/cover.svg" width="100%" alt="CS408 RAG · 可评测的 408 真题 RAG + Tool Calling 助教"></a></h1>

[![CS408 RAG tests](https://github.com/OXWWXO/cs408-rag/actions/workflows/test.yml/badge.svg)](https://github.com/OXWWXO/cs408-rag/actions/workflows/test.yml)
[![Eval Report](https://img.shields.io/badge/在线评测报告-300题分组-006B70)](https://oxwwxo.github.io/cs408-rag/)

一个**零外部 API Key 即可本地运行与验证**的 RAG + Tool Calling + 离线消融评测 MVP，基于 [CS408 Lab](https://github.com/OXWWXO/cs408-lab) 的结构化真题与笔记构建（**570 条文档**：470 道 2017–2026 真题 + 100 条复习笔记，其中 48 道真题带可推演参数），并预留任意 OpenAI 兼容 `/chat/completions` 与 `/embeddings` 接入能力。

> 在线查看 [300 题分组评测报告](https://oxwwxo.github.io/cs408-rag/) · 底层流式性能评测（TTFT / TPS / P95 / 并发限流）见 [LLM Bench](https://github.com/OXWWXO/llm-bench) · 交互式实验动画见 [CS408 Lab](https://oxwwxo.github.io/cs408-lab/)。

> 在离线报告的「检索轨迹」中输入题干或目标 ID（如 `exam:2019-17`），勾选排名差异可定位各策略首个命中位置不同的查询。

**[打开检索轨迹 ↗](https://oxwwxo.github.io/cs408-rag/#library)**　·　[浏览全部作品](https://oxwwxo.github.io/)

<details>
<summary>查看 CS408 RAG 实际界面</summary>

[![CS408 RAG 实机截图](docs/interface.webp)](https://oxwwxo.github.io/cs408-rag/#library)

</details>

## 追踪一道题如何从召回走到答案

![CS408 RAG 的 15 秒操作演示](docs/demo.gif)

打开报告底部的「检索轨迹」，切换问题，比较四种模式的前五条文档。✓ 表示命中期望文档。100 题开发集的混合重排 Hit@5 为 100%，宏平均 Recall@5 为 96.9%。16 题有多个可接受目标，后者会衡量这些目标被覆盖的程度。

独立目标集固定在 `data/holdout.json`。70 条单字替换、50 条题名截断、40 条跨科组合、40 条题号定位均由语料合成，目标 ID 与开发集隔离。标题重合度高，适合回归检查，不能代表用户真实问题。报告另对 160 个单目标回答检查首引与参考解析末步的原文匹配，全文事实仍需人工核验。离线回答增加关键词证据检查后，8 个域外探针中的拒答由 0 次增至 7 次。这些探针已用于调试，不是独立泛化评测。

可选对照实验需安装 `sentence-transformers>=4` 并准备可信的本地模型目录。分别运行 `python eval.py --embedding ./models/bge-m3 --output neural-report/vector` 和 `python eval.py --embedding ./models/bge-m3 --cross ./models/bge-reranker-v2-m3 --output neural-report/cross`。模型只从本地加载。对比两份报告中的 hybrid_rerank 行，单独观察重排变化。仓库随附报告使用默认 TF-IDF 和规则重排。

### 实现与演进

![查询 → BM25 与向量双路召回 → RRF 融合 → 重排 → 引用与工具验算](docs/architecture.svg)

[更新日志](CHANGELOG.md) · [版本发布](https://github.com/OXWWXO/cs408-rag/releases) · [全部作品](https://oxwwxo.github.io/)

**Roadmap**　引入人工标注的未见问题，对照不同模型的错误类型。

## 它解决了什么问题？

直接问大模型考研 408 题容易出现三个问题：
1. **找不到出处 / 容易瞎编** → 用 **BM25 + 向量余弦 + RRF 融合 + 重排** 召回原题与笔记，回答附 `[exam:2025-26]` 引用和在线实验链接。
2. **算法题心算容易错** → 用 **Tool Calling** 把页面置换（LRU / FIFO / OPT）、银行家算法安全序列、磁盘调度（FCFS / SSTF）交给确定性模拟器验算。
3. **改了检索策略不知道到底变好没** → 内置 **100 题开发集消融评测**，一键生成离线 HTML 报告 `eval-report/index.html`。

## 架构流程

```text
用户提问
  ├─► BM25 关键词召回 (Okapi BM25, 中文双字词 + ASCII/公式/题号)
  ├─► 向量余弦召回 (默认零依赖 char n-gram TF-IDF + 同义词；可选 OpenAI /embeddings)
  ▼
Hybrid RRF 融合 + 头部候选并集 + 题号元数据路由
  ▼
多特征 Rerank (保留原始余弦分 + 题号精确命中 + 主题/章节覆盖 + 意图匹配)
  ▼
Tool Calling 路由与执行 (simulate_page_replacement / banker_safety / disk_schedule / lookup_exam_lab)
  ▼
带引用式回答 (默认离线抽取式；可选 --live 接 OpenAI 兼容 Chat + Function Calling)
```

## 60 秒起步（零 Key，仅 Python 3.10+ 标准库）

```powershell
# 1. 运行自动化单元测试
py -3 -m unittest discover -s tests -v

# 2. 运行 300 题离线消融评测，生成 eval-report/index.html
py -3 eval.py

# 3. 启动本地 Web 演示（http://127.0.0.1:8780）
py -3 server.py
```

*(macOS / Linux 将 `py -3` 换为 `python3`。若修改了上游 `cs408-lab` 语料，可运行 `node scripts/export_corpus.mjs` 重新导出 `data/corpus.json`。)*

## 离线消融评测结果（100 题实测）

测试集构成（`data/eval_set.json`，共 100 题）：**口语改写 / 同义语义 26 题** + **题干节选（隐去题号）35 题** + **考点与题号定位 39 题**。

| 检索模式 | Hit@1 | Hit@3 | Hit@5 | MRR@5 | 平均耗时 | 口语改写 Hit@5 | 题干节选 Hit@5 | 考点/题号 Hit@5 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 关键词 | 85.0% | 87.0% | 89.0% | 0.8628 | 0.85 ms | 92.3% | 100.0% | 76.9% |
| 局部向量余弦 | 75.0% | 82.0% | 83.0% | 0.7858 | 4.22 ms | 84.6% | 100.0% | 66.7% |
| Hybrid RRF 融合 | 79.0% | 85.0% | 86.0% | 0.8208 | 5.75 ms | 96.2% | 100.0% | 66.7% |
| **Hybrid + Rerank** | **95.0%** | **100.0%** | **100.0%** | **0.9733** | 5.89 ms | **100.0%** | **100.0%** | **100.0%** |

- **Tool Calling 确定性验算**：**6 / 6（100.0%）** 通过（含 2025-26 LRU 6 次缺页 / 46.2%、2019-29 LRU 5 次置换、2018-26 不安全、2020-27 `P2→P1→P3`、2019-44 SSTF 寻道次序、Belady 异常 3 框 9 次 < 4 框 10 次）。
- **调优复盘（真实踩坑记录）**：
  1. 初版 `hybrid_rrf` 在 `topic_and_id` 桶掉到 66.7%，原因是按年份召回 `recall_k=24` 时，部分精确题号文档被同年份其他题目挤出候选池；加入题号元数据路由后恢复到 100.0%。
  2. 初版口语题“页框增加以后缺页率反而上升的现象叫什么”中，向量检索已将 `note:16-4`（Belady）排在 `#1`（余弦 `0.4028` vs `#2` `0.0506`），但 RRF 只保留排名丢掉了分差，且泛词 `"异常"` 带来噪音；清理同义词噪音并把原始余弦分与概念意图（不给“叫什么”类问题加推演题奖励）纳入重排后解决。
- **方法论局限（如实说明）**：离线向量检索采用 `char n-gram TF-IDF + 同义词扩展`，并非神经 Embedding 模型；`100%` 指开发集 Hit@5，不代表开放式未见提问的线上准确率。

## 接入真实 OpenAI 兼容模型（可选）

`assistant.py` 与 `retriever.py` 已内置标准库 HTTP 适配器（禁用 HTTP 重定向、密钥仅从环境变量读取）：
- 在 `CS408Assistant.ask(..., live=True, base_url=..., model=...)` 中挂载 `TOOLS_SCHEMA`，模型可自主发起 Function Calling 并由本地确定性模拟器执行。
- 可传入 `OpenAIEmbeddingIndex(..., cache_path=Path("data/embeddings_cache.json"))` 替换离线向量索引，带本地 JSON 缓存避免重复计费。

## 目录结构

```text
scripts/export_corpus.mjs  从 cs408-lab 提取 470 道真题 + 100 条笔记 + 48 组推演参数
data/corpus.json           结构化知识库语料（570 条）
data/eval_set.json         可复现的 100 题开发集
retriever.py               BM25 / 局部向量 / OpenAI Embedding / RRF / Rerank
tools.py                   确定性模拟器、路由分发与 OpenAI Function Calling Schema
assistant.py               RAG + Tool Calling 编排器（离线 grounded / 线上 live）
eval.py                    消融评测脚本与离线 HTML 报告生成器
server.py & web/           零依赖本地 Web 演示界面
tests/test_rag.py          单元与端到端回归测试
```
