"""CS408 RAG 自动化评测与消融实验：对比 BM25 / 向量 / Hybrid RRF / Hybrid + Rerank。"""

from __future__ import annotations

import argparse
import html
import json
import random
from pathlib import Path
from typing import Any

from retriever import HybridRetriever
from tools import execute_tool, route_and_execute

ROOT = Path(__file__).resolve().parent
CORPUS_PATH = ROOT / "data" / "corpus.json"
EVAL_SET_PATH = ROOT / "data" / "eval_set.json"
REPORT_DIR = ROOT / "eval-report"

# 手工构造的口语化/同义改写查询（用于检验语义与混合召回相对纯关键词的优势）。
SEMANTIC_SPECS: list[tuple[str, list[str], str]] = [
    ("页框增加以后缺页率反而上升的现象叫什么", ["Belady", "页框", "FIFO"], "note"),
    ("三个一模一样的确认号会触发 TCP 什么机制", ["快重传", "重复", "ACK"], "any"),
    ("怎么把多个相邻子网合并减少路由表项", ["路由聚合", "聚合", "CIDR"], "any"),
    ("环形数组怎么判断队满和队空", ["循环队列", "front", "rear"], "note"),
    ("即使有完整旁路，LW 后紧邻使用为什么还要停顿", ["LW", "旁路", "停顿"], "any"),
    ("分支猜错一次要清空哪些流水线指令", ["分支", "清空", "误判"], "any"),
    ("怎么判定资源分配存不存在安全序列避免死锁", ["银行家", "安全序列"], "any"),
    ("同一磁道不断有新请求会导致磁臂黏着怎么办", ["磁臂黏着", "SSTF", "FCFS"], "any"),
    ("两个硬链接各自打开文件时读写指针共享吗", ["硬链接", "偏移量", "inode"], "any"),
    ("请求分页系统里缺页率和平均访存时间的关系", ["缺页率", "访存", "请求分页"], "any"),
    ("用户程序怎么从用户态切进内核态申请服务", ["系统调用", "陷入", "trap"], "any"),
    ("条件变量 wait 会不会把管程使用权放开", ["条件变量", "wait", "管程"], "any"),
    ("纯用户级线程需不需要操作系统逐个建控制块", ["用户级线程", "控制块"], "any"),
    ("文件又想动态追加又想随机定位应该选哪种分配", ["随机", "索引分配", "链式"], "any"),
    (
        "自旋锁和记录型信号量在让权等待上有什么区别",
        ["自旋锁", "让权等待", "信号量"],
        "any",
    ),
    ("最优二叉树合并权值得到的 WPL 怎么算", ["哈夫曼", "WPL"], "any"),
    ("单源最短路径算法松弛操作是怎么确定距离的", ["Dijkstra", "最短路径"], "any"),
    ("KMP 模式匹配里失配以后模式串往回跳看什么表", ["KMP", "next"], "any"),
    ("大顶堆删掉堆顶以后要怎么重新调整", ["大顶堆", "堆"], "any"),
    ("散列表线性探测和平方探测遇到冲突怎么找空位", ["线性探测", "平方探测"], "any"),
    ("浮点数阶码和尾数用什么编码表示", ["IEEE", "阶码", "尾数", "浮点"], "any"),
    ("高速缓存组相联映射怎么切分主存地址", ["Cache", "组相联", "映射"], "any"),
    ("TCP 拥塞窗口在慢开始和拥塞避免阶段怎么变化", ["拥塞", "慢开始", "cwnd"], "any"),
    ("IPv4 数据报经过小 MTU 链路怎么分片计算偏移", ["分片", "MTU", "偏移"], "any"),
    ("时间片用完但没运行结束的进程进入哪个队列", ["时间片", "就绪", "阻塞"], "any"),
    ("DMA 传送整块磁盘数据完之后怎么通知 CPU", ["DMA", "中断"], "any"),
    (
        "索引结点里直接地址和各级间接地址决定什么上限",
        ["inode", "间接", "最大长度"],
        "any",
    ),
    ("最佳适应分区分配为什么容易产生很多小碎片", ["最佳适应", "碎片"], "any"),
    ("非抢占式调度和抢占式调度的平均周转时间计算", ["周转时间", "调度"], "any"),
    ("DNS 域名解析中递归和迭代查询有什么差别", ["DNS", "递归", "迭代"], "any"),
]


def _find_targets(
    docs: list[dict[str, Any]], keywords: list[str], kind_pref: str
) -> list[str]:
    scored: list[tuple[int, str]] = []
    for d in docs:
        if kind_pref != "any" and d["kind"] != kind_pref:
            continue
        hay = f"{d.get('topic', '')} {d.get('prompt', '')} {d.get('body', '')}".lower()
        hits = sum(1 for kw in keywords if kw.lower() in hay)
        if hits >= min(2, len(keywords)):
            scored.append((hits, d["id"]))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [doc_id for _, doc_id in scored[:4]]


def build_eval_set(docs: list[dict[str, Any]], seed: int = 42) -> list[dict[str, Any]]:
    """确定性构建 100 题黄金评测集（3 类查询：语义口语 / 题干改写 / 考点定位）。"""
    rng = random.Random(seed)
    items: list[dict[str, Any]] = []
    used_queries: set[str] = set()

    # Bucket 1: 30 道口语化/同义改写查询（允许多个等价真值 doc_id）
    for query, keywords, kind_pref in SEMANTIC_SPECS:
        targets = _find_targets(docs, keywords, kind_pref)
        if not targets:
            targets = _find_targets(docs, keywords, "any")
        if targets:
            items.append(
                {
                    "id": f"eval-{len(items) + 1:03d}",
                    "bucket": "semantic",
                    "query": query,
                    "expected_ids": targets,
                }
            )
            used_queries.add(query)

    # Bucket 2: 35 道真实真题题干节选（隐去年份题号，贴近学生拍照/复制提问）
    exams = [d for d in docs if d["kind"] == "exam" and d.get("prompt")]
    rng.shuffle(exams)
    for d in exams:
        if len([x for x in items if x["bucket"] == "prompt_excerpt"]) >= 35:
            break
        prompt = d["prompt"].replace("选 ", " ").strip()
        snippet = prompt[:42].rstrip("，。；？ ")
        q = f"{d['subject']}真题里问：{snippet}？"
        if q in used_queries:
            continue
        items.append(
            {
                "id": f"eval-{len(items) + 1:03d}",
                "bucket": "prompt_excerpt",
                "query": q,
                "expected_ids": [d["id"]],
            }
        )
        used_queries.add(q)

    # Bucket 3: 35 道考点主题 + 章节提问（含部分显式题号定位，模拟真实查询分布）
    exam_topics = [d for d in docs if d["kind"] == "exam"]
    rng.shuffle(exam_topics)
    for idx, d in enumerate(exam_topics):
        if len(items) >= 100:
            break
        if idx % 3 == 0:
            q = f"{d['year']} 年第 {d['number']} 题怎么解？"
        else:
            q = f"{d['chapter']}里的「{d['topic']}」真题和解析"
        if q in used_queries:
            continue
        items.append(
            {
                "id": f"eval-{len(items) + 1:03d}",
                "bucket": "topic_and_id",
                "query": q,
                "expected_ids": [d["id"]],
            }
        )
        used_queries.add(q)

    return items[:100]


def evaluate_tool_cases(retriever: HybridRetriever) -> dict[str, Any]:
    """核验确定性工具在典型 408 真题上的端到端路由与计算准确率。"""
    corpus_by_id = {d["id"]: d for d in retriever.docs}
    cases = [
        (
            "2025 年第 26 题 LRU 缺页怎么算",
            "simulate_page_replacement",
            lambda out: out["faults"] == 6 and out["fault_rate"] == 46.2,
        ),
        (
            "2019 年第 29 题 LRU 页面置换几次",
            "simulate_page_replacement",
            lambda out: out["replacements"] == 5 and out["faults"] == 9,
        ),
        (
            "2018 年第 26 题银行家算法有没有安全序列",
            "banker_safety",
            lambda out: out["safe"] is False,
        ),
        (
            "2020 年第 27 题银行家安全序列是什么",
            "banker_safety",
            lambda out: out["safe"] is True and out["sequence"] == ["P2", "P1", "P3"],
        ),
        (
            "2019 年第 44 题 SSTF 磁盘调度次序",
            "disk_schedule",
            lambda out: out["order"] == [100, 101, 110, 60],
        ),
        (
            "Belady 异常 FIFO 3个页框和4个页框缺页多少次",
            "simulate_page_replacement",
            lambda out: out["algo"] == "FIFO" and out["faults"] in (9, 10),
        ),
    ]
    passed = 0
    details = []
    for query, expected_tool, check in cases:
        hits = retriever.retrieve(query, mode="hybrid_rerank", top_k=3)["hits"]
        calls = route_and_execute(query, hits, corpus_by_id)
        matched = [c for c in calls if c["tool"] == expected_tool]
        ok = any(check(c["output"]) for c in matched)
        if ok:
            passed += 1
        details.append({"query": query, "expected_tool": expected_tool, "ok": ok})
    return {
        "total": len(cases),
        "passed": passed,
        "accuracy": round(passed / len(cases) * 100, 1),
        "details": details,
    }


def run_eval(
    retriever: HybridRetriever, eval_set: list[dict[str, Any]]
) -> dict[str, Any]:
    modes = list(HybridRetriever.MODES)
    summary: dict[str, Any] = {}

    for mode in modes:
        r1 = r3 = r5 = 0
        recall = {k: 0.0 for k in (1, 3, 5)}
        traces = []
        mrr_sum = 0.0
        lat_sum = 0.0
        bucket_stats: dict[str, dict[str, float]] = {}

        for item in eval_set:
            expected = set(item["expected_ids"])
            res = retriever.retrieve(item["query"], mode=mode, top_k=5)
            lat_sum += res["latency_ms"]
            got = [h["id"] for h in res["hits"]]
            for k in recall:
                recall[k] += len(expected.intersection(got[:k])) / len(expected)
            traces.append(
                dict(
                    query=item["query"],
                    expected=sorted(expected),
                    hits=[(h["id"], h["score"]) for h in res["hits"]],
                )
            )
            hit_rank = next(
                (i + 1 for i, gid in enumerate(got) if gid in expected), None
            )

            b = bucket_stats.setdefault(item["bucket"], {"n": 0, "r5": 0})
            b["n"] += 1
            if hit_rank is not None:
                if hit_rank <= 1:
                    r1 += 1
                if hit_rank <= 3:
                    r3 += 1
                if hit_rank <= 5:
                    r5 += 1
                    b["r5"] += 1
                mrr_sum += 1.0 / hit_rank

        n = len(eval_set)
        summary[mode] = {
            "queries": n,
            "traces": traces,
            **{
                f"recall_at_{k}": round(value / n * 100, 1)
                for k, value in recall.items()
            },
            "hit_at_1": round(r1 / n * 100, 1),
            "hit_at_3": round(r3 / n * 100, 1),
            "hit_at_5": round(r5 / n * 100, 1),
            "mrr_at_5": round(mrr_sum / n, 4),
            "avg_latency_ms": round(lat_sum / n, 3),
            "by_bucket_hit5": {
                bk: round(st["r5"] / st["n"] * 100, 1)
                for bk, st in bucket_stats.items()
            },
        }

    tool_eval = evaluate_tool_cases(retriever)
    return {
        "corpus_size": len(retriever.docs),
        "eval_queries": len(eval_set),
        "modes": summary,
        "tools": tool_eval,
    }


def render_html(report: dict[str, Any]) -> str:
    labels = {
        "bm25": "BM25 关键词",
        "vector": "局部向量余弦",
        "hybrid_rrf": "Hybrid RRF 融合",
        "hybrid_rerank": "Hybrid + Rerank",
    }
    rows = []
    for mode, m in report["modes"].items():
        b = m["by_bucket_hit5"]
        rows.append(
            f"<tr>"
            f"<td><strong>{html.escape(labels.get(mode, mode))}</strong></td>"
            f"<td>{m['hit_at_1']:.1f}%</td>"
            f"<td>{m['hit_at_3']:.1f}%</td>"
            f"<td><strong>{m['hit_at_5']:.1f}%</strong></td>"
            f"<td>{m['recall_at_5']:.1f}%</td>"
            f"<td>{m['mrr_at_5']:.4f}</td>"
            f"<td>{m['avg_latency_ms']:.2f} ms</td>"
            f"<td>{b.get('semantic', 0):.1f}%</td>"
            f"<td>{b.get('prompt_excerpt', 0):.1f}%</td>"
            f"<td>{b.get('topic_and_id', 0):.1f}%</td>"
            f"</tr>"
        )

    bars = []
    for mode, m in report["modes"].items():
        bars.append(
            f'<div class="bar-row">'
            f'<span class="bar-label">{html.escape(labels.get(mode, mode))}</span>'
            f'<div class="bar-track"><div class="bar-fill" style="width:{m["hit_at_5"]}%"></div></div>'
            f'<span class="bar-val">{m["hit_at_5"]:.1f}%</span>'
            f"</div>"
        )

    tool_rows = "".join(
        f"<tr><td>{html.escape(d['query'])}</td><td><code>{html.escape(d['expected_tool'])}</code></td>"
        f'<td class="{"ok" if d["ok"] else "bad"}">{"通过" if d["ok"] else "失败"}</td></tr>'
        for d in report["tools"]["details"]
    )

    extra = report.get("holdout")
    panel = ""
    if extra:
        panel = "<section><h2>独立目标集 · 200 题</h2><p>合成压力测试，目标文档与开发集隔离。跨章节要求同时找回两个目标。</p><table><tr><th>模式</th><th>Hit@5</th><th>Recall@5</th><th>错字 Hit@5</th><th>跨章节 Hit@5</th></tr>"
        for name, m in extra["modes"].items():
            panel += f"<tr><td>{html.escape(name)}</td><td>{m['hit_at_5']}%</td><td>{m['recall_at_5']}%</td><td>{m['by_bucket_hit5']['typo']}%</td><td>{m['by_bucket_hit5']['combined']}%</td></tr>"
        panel += "</table><p>" + html.escape(extra["quality"]) + "</p></section>"
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark">
<meta name="description" content="CS408 RAG 离线消融评测报告：{report["corpus_size"]} 条语料、{report["eval_queries"]} 题开发集，对比 BM25、向量、RRF 融合与重排及 Tool Calling 确定性验算结果。">
<meta property="og:type" content="website">
<meta property="og:title" content="CS408 RAG 离线消融评测报告">
<meta property="og:description" content="BM25 / 向量 / Hybrid RRF / Hybrid + Rerank 及 Tool Calling 确定性验算结果。">
<meta property="og:url" content="https://oxwwxo.github.io/cs408-rag/">
<meta property="og:image" content="https://raw.githubusercontent.com/OXWWXO/cs408-rag/main/docs/cover.svg">
<meta name="twitter:card" content="summary_large_image">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 36 36'%3E%3Crect width='36' height='36' rx='8' fill='%23006B70'/%3E%3Cpath d='M10 24l5-8 4 5 7-10' stroke='%23fff' stroke-width='2.6' fill='none' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E" type="image/svg+xml">
<title>CS408 RAG 消融评测报告</title>
<style>
  :root {{ --bg:#f4f7f7; --card:#ffffff; --ink:#152b42; --body:#253849; --muted:#52697a; --teal:#006b70; --teal-soft:#eaf4f4; --line:#d6e2e5; --track:#eaf1f2; --th:#f2f7f8; --hero:#0f343c; --hero-ink:#eef8f8; --hero-sub:#b9dfdf; --accent:#2dd4bf; --shadow:0 1px 3px rgba(15,52,60,.04),0 10px 26px rgba(15,52,60,.05); }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --bg:#0d1419; --card:#141e25; --ink:#e8f1f5; --body:#cbd8df; --muted:#8ea3b0; --teal:#4fd1c5; --teal-soft:#152c30; --line:#25343f; --track:#1e2d36; --th:#18242c; --hero:#0d272d; --hero-ink:#ecf7f7; --hero-sub:#98c7c7; --shadow:0 2px 10px rgba(0,0,0,.28); }}
  }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font:14px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif; color:var(--body); background:var(--bg); font-variant-numeric:tabular-nums; }}
  main {{ max-width:1040px; margin:0 auto; padding:28px 18px 48px; }}
  .hero {{ background:linear-gradient(100deg,#111c37 50%,#151d3aa6),repeating-linear-gradient(75deg,#91acf3 0 3px,#1c305e 3px 15px,#ffbe79 15px 18px,#4b5192 18px 41px,#091429 41px 49px); color:var(--hero-ink); border-radius:20px; padding:34px 32px; margin-bottom:18px; box-shadow:var(--shadow); }}
  .eyebrow {{ font:800 12px/1 ui-monospace,SFMono-Regular,Consolas,monospace; letter-spacing:.14em; color:#5eead4; margin-bottom:12px; }}
  h1 {{ margin:0 0 8px; color:#fff; font-size:clamp(25px,4vw,36px); line-height:1.18; letter-spacing:-.02em; }}
  .sub {{ color:#d8f3f2; margin:0; font-size:14px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(165px,1fr)); gap:12px; margin-bottom:18px; }}
  .kpi {{ background:var(--card); border:1px solid var(--line); border-top:4px solid #0284c7; border-radius:14px; padding:16px 18px; box-shadow:var(--shadow); }}
  .kpi:nth-child(2) {{ border-top-color:#8b5cf6; }}
  .kpi:nth-child(3) {{ border-top-color:#0d9488; }}
  .kpi:nth-child(4) {{ border-top-color:#f97316; }}
  .kpi span {{ display:block; font-size:12px; color:var(--muted); margin-bottom:4px; font-weight:600; }}
  .kpi strong {{ display:block; font-size:28px; line-height:1.2; color:var(--ink); letter-spacing:-.02em; }}
  .kpi.hl strong {{ color:var(--teal); }}
  .kpi:nth-child(4) strong {{ color:#ea580c; }}
  @media (prefers-color-scheme: dark) {{ .kpi:nth-child(4) strong {{ color:#fb923c; }} }}
  .card, section {{ background:var(--card); border:1px solid var(--line); border-radius:14px; padding:20px 22px; margin-bottom:16px; box-shadow:var(--shadow); overflow-x:auto; }}
  h2 {{ margin:0 0 14px; font-size:16px; color:var(--teal); display:flex; align-items:center; gap:8px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:10px 10px; border-bottom:1px solid var(--line); }}
  th {{ color:var(--ink); background:var(--th); font-weight:600; white-space:nowrap; }}
  .bar-row {{ display:grid; grid-template-columns:152px 1fr 68px; gap:12px; align-items:center; margin:12px 0; }}
  .bar-label {{ font-weight:600; color:var(--ink); }}
  .bar-track {{ height:16px; background:var(--track); border-radius:999px; overflow:hidden; }}
  .bar-fill {{ height:100%; background:linear-gradient(90deg,#0ea5e9,#0284c7); border-radius:999px; }}
  .bar-row:nth-of-type(2) .bar-fill {{ background:linear-gradient(90deg,#a855f7,#7c3aed); }}
  .bar-row:nth-of-type(3) .bar-fill {{ background:linear-gradient(90deg,#f59e0b,#ea580c); }}
  .bar-row:nth-of-type(4) .bar-fill {{ background:linear-gradient(90deg,#14b8a6,#0f766e); }}
  .bar-val {{ text-align:right; font-weight:800; color:var(--teal); }}
  .ok {{ color:#0f766e; font-weight:700; }}
  .bad {{ color:#dc2626; font-weight:700; }}
  @media (prefers-color-scheme: dark) {{ .ok {{ color:#4fd1c5; }} .bad {{ color:#f87171; }} }}
  code {{ font:12px ui-monospace,SFMono-Regular,Consolas,monospace; background:var(--teal-soft); color:var(--teal); padding:2px 6px; border-radius:6px; }}
  #detail {{ overflow-wrap:anywhere; margin-top:12px; padding:12px 14px; background:var(--th); border-radius:10px; font:12.5px/1.7 ui-monospace,SFMono-Regular,Consolas,monospace; }}
  #detail p {{ margin:4px 0; }}
  #pick {{ width:100%; max-width:100%; padding:9px 11px; border:1px solid var(--line); border-radius:8px; background:var(--card); color:var(--ink); font:inherit; }}
  @media(max-width:600px) {{
    main {{ padding:14px 10px 28px; }}
    .hero {{ padding:22px 18px; }}
    .bar-row {{ grid-template-columns:108px 1fr 52px; font-size:12px; gap:6px; }}
    table {{ min-width:610px; }}
  }}
  @media print {{ body {{ background:#fff; color:#111; }} .hero {{ background:#0f343c !important; }} .card, section, .kpi {{ box-shadow:none; break-inside:avoid; }} }}
  .note {{ font-size:12px; color:var(--muted); margin:12px 0 0; }}

  .hero,.kpi,section,.card {{border-radius:5px}}
  .hero a {{display:inline-block;margin-top:16px;color:#ffe2b2;font-weight:bold}}
  .lookup {{display:flex;flex-wrap:wrap;align-items:center;gap:12px;margin-bottom:12px}}
  .lookup input[type=search] {{font:inherit;flex:1;min-width:150px;background:var(--card);color:var(--ink);border:1px solid var(--line);padding:9px}}
  #detail strong {{font-size:14px;color:var(--ink)}}
  #detail p {{border-top:1px solid var(--line);padding:10px 0}}
  #detail b {{color:var(--teal)}}
  #library {{scroll-margin-top:18px}}
</style>
</head>
<body>
<main>
  <header class="hero">
    <div class="eyebrow">04 / CS408 RAG · ABLATION REPORT</div>
    <h1>CS408 RAG 离线消融评测报告</h1>
    <p class="sub">语料规模：{report["corpus_size"]} 条（470 道真题 + 100 条复习笔记） · 开发集：{report["eval_queries"]} 题 · 后端：{html.escape(" / ".join(report.get("backend", ["TF-IDF", "规则重排"])))}</p>
    <a href="#library">查找题目与排名变化 ↓</a>
  </header>
  <div class="kpis">
    <div class="kpi"><span>知识库语料</span><strong>{report["corpus_size"]}</strong></div>
    <div class="kpi"><span>开发集规模</span><strong>{report["eval_queries"]} 题</strong></div>
    <div class="kpi hl"><span>混合重排 Hit@5</span><strong>{report["modes"].get("hybrid_rerank", {}).get("hit_at_5", 0):.1f}%</strong></div>
    <div class="kpi hl"><span>Tool Calling 验算</span><strong>{report["tools"]["passed"]} / {report["tools"]["total"]}</strong></div>
  </div>
  <section class="card">
    <h2>Hit@5 对比</h2>
    {"".join(bars)}
  </section>
  <section class="card">
    <h2>四种检索策略详细指标</h2>
    <table>
      <thead><tr><th>模式</th><th>Hit@1</th><th>Hit@3</th><th>Hit@5</th><th>Recall@5</th><th>MRR@5</th><th>平均耗时</th><th>口语改写 Hit@5</th><th>题干节选 Hit@5</th><th>考点/题号 Hit@5</th></tr></thead>
      <tbody>{"".join(rows)}</tbody>
    </table>
    <p class="note">说明：本报告在零外部 API Key 下实测生成。向量与重排配置为 {html.escape(" / ".join(report.get("backend", ["TF-IDF", "规则重排"])))}。</p>
  </section>
  <section class="card">
    <h2>Tool Calling 确定性验算测试（{report["tools"]["passed"]}/{report["tools"]["total"]}）</h2>
    <table>
      <thead><tr><th>测试查询</th><th>期望工具</th><th>结果</th></tr></thead>
      <tbody>{tool_rows}</tbody>
    </table>
  </section>
  {panel}
  <section id="library"><h2>检索轨迹</h2><p>Hit 统计任一命中，Recall 统计期望文档覆盖率。分数仅供同一阶段内比较。</p>
  <div class="lookup">
    <input id="find" type="search" placeholder="搜索题干或目标 ID" aria-label="搜索题干或目标 ID">
    <label><input id="diff" type="checkbox"> 仅看首个命中排名不同的题</label>
    <output id="total" aria-live="polite"></output>
  </div>
  <select id="pick" aria-label="匹配的题目"></select><div id="detail"></div></section>
  <script>
  const traces={json.dumps(report.get("holdout", report)["modes"], ensure_ascii=True).replace("<", chr(92) + "u003c")};
  const pick=document.querySelector('#pick'), detail=document.querySelector('#detail');

  const search = document.querySelector('#find'), diff = document.querySelector('#diff');
  function rank(trace) {{
    return trace.hits.findIndex(([id]) => trace.expected.includes(id)) + 1;
  }}
  function renderTrace() {{
    detail.replaceChildren();
    if (!pick.value) {{
      detail.textContent = '没有符合条件的题目，请更换关键词或取消勾选。';
      return;
    }}
    const index = Number(pick.value);
    const summary = document.createElement('strong');
    summary.textContent = traces.bm25.traces[index].query + ' · 目标 ' + traces.bm25.traces[index].expected.join('、');
    detail.append(summary);
    for (const [mode,m] of Object.entries(traces)) {{
      const t = m.traces[index], line = document.createElement('p');
      const pos = rank(t), title = document.createElement('b');
      title.textContent = mode + ' · ' + (pos ? '首个命中第 ' + pos + ' 名' : '未命中');
      line.append(title, document.createElement('br'));
      line.append(t.hits.map(([id,s]) => (t.expected.includes(id) ? '✓ ' : '') + id + ' (' + s + ')').join(' → '));
      detail.append(line);
    }}
  }}
  function filterTraces() {{
    const q = search.value.trim().toLowerCase();
    const previous = pick.value;
    pick.replaceChildren();
    traces.bm25.traces.forEach((t,i) => {{
      if (![t.query, ...t.expected].some(x => x.toLowerCase().includes(q))) return;
      if (diff.checked && Object.values(traces).every(m => rank(m.traces[i]) === rank(t))) return;
      pick.add(new Option(t.query, i, false, String(i) === previous));
    }});
    pick.disabled = !pick.length;
    document.querySelector('#total').textContent = pick.length + ' 题';
    renderTrace();
  }}
  search.oninput = diff.onchange = filterTraces;
  pick.onchange = renderTrace;
  filterTraces();
  </script>
</main>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="CS408 RAG 消融评测")
    parser.add_argument(
        "--rebuild-set", action="store_true", help="重新生成 100 题开发集"
    )
    parser.add_argument("--embedding", help="本地 SentenceTransformer 目录")
    parser.add_argument("--cross", help="本地 CrossEncoder 目录")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = args.output or (
        ROOT / "neural-report" if args.embedding or args.cross else REPORT_DIR
    )

    retriever = HybridRetriever.from_corpus(CORPUS_PATH)
    if args.rebuild_set or not EVAL_SET_PATH.exists():
        eval_set = build_eval_set(retriever.docs)
        EVAL_SET_PATH.write_text(
            json.dumps(eval_set, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    else:
        eval_set = json.loads(EVAL_SET_PATH.read_text(encoding="utf-8"))

    from extension import configure, quality

    configure(retriever, args.embedding, args.cross)
    report = run_eval(retriever, eval_set)
    holdout = json.loads((ROOT / "data/holdout.json").read_text(encoding="utf8"))
    if {i for q in eval_set for i in q["expected_ids"]} & {
        i for q in holdout for i in q["expected_ids"]
    }:
        raise ValueError("测试目标与开发集重叠")
    report["holdout"] = run_eval(retriever, holdout)
    report["holdout"]["quality"] = quality(retriever, holdout)
    report["backend"] = [
        Path(x).name if x else default
        for x, default in [(args.embedding, "TF-IDF"), (args.cross, "规则重排")]
    ]
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out / "index.html").write_text(render_html(report), encoding="utf-8")

    print(
        f"Corpus: {report['corpus_size']} docs | Eval set: {report['eval_queries']} queries"
    )
    for mode, m in report["modes"].items():
        print(
            f"{mode:15s}  Hit@1={m['hit_at_1']:5.1f}%  Hit@3={m['hit_at_3']:5.1f}%  "
            f"Hit@5={m['hit_at_5']:5.1f}%  MRR@5={m['mrr_at_5']:.4f}  avg={m['avg_latency_ms']:.2f}ms  "
            f"buckets={m['by_bucket_hit5']}"
        )
    print(
        f"Tools: {report['tools']['passed']}/{report['tools']['total']} ({report['tools']['accuracy']}%)"
    )
    print("Report:", out / "index.html")


if __name__ == "__main__":
    main()
