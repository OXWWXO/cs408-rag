"""CS408 RAG + Tool Calling 编排器：默认零 Key 离线可运行，可选接入任意 OpenAI 兼容 API。"""

from __future__ import annotations

import http.client
import json
import os
import time
from typing import Any
from urllib.parse import urlsplit

from retriever import HybridRetriever, tokenize, expand_query_terms, normalize_exam_id
from tools import TOOLS_SCHEMA, execute_tool, route_and_execute


def format_tool_summary(call: dict[str, Any]) -> str:
    name = call["tool"]
    out = call["output"]
    if name == "simulate_page_replacement":
        preload = f"（预装 {out['preload']}）" if out["preload"] else ""
        evicted_steps = [
            f"第 {s['step']} 次访页 {s['page']} 淘汰 {s['evicted']}"
            for s in out["steps"]
            if s["evicted"] is not None
        ]
        detail = "；".join(evicted_steps[:6])
        if len(evicted_steps) > 6:
            detail += f" …共 {len(evicted_steps)} 次置换"
        return (
            f"【工具验算 · {out['algo']} 页面置换】{out['frames_count']} 个页框{preload}，"
            f"共访问 {out['total_accesses']} 次：缺页 {out['faults']} 次，"
            f"置换 {out['replacements']} 次，缺页率 {out['fault_rate']}%。"
            + (f"（{detail}）" if detail else "")
        )
    if name == "banker_safety":
        if out["safe"]:
            return (
                f"【工具验算 · 银行家算法】存在安全序列：{' → '.join(out['sequence'])}，"
                f"全部完成后 Work={out['remaining_work']}。"
            )
        return (
            f"【工具验算 · 银行家算法】当前状态不安全！已完成 {out['sequence'] or '无'}，"
            f"剩余 Work={out['remaining_work']}，无法满足 {out['blocked']}。"
        )
    if name == "disk_schedule":
        return (
            f"【工具验算 · {out['algo']} 磁盘调度】从磁道 {out['head']} 出发，"
            f"服务次序：{' → '.join(map(str, out['order']))}，"
            f"总寻道 {out['total_seek']}（平均 {out['avg_seek']}）。"
        )
    if name == "lookup_exam_lab" and out.get("found"):
        tag = "可直接代入参数推演" if out.get("runnable") else "关联同考点解析"
        return f"【实验跳转】{out['title']}（{tag}）：{out['lab_url']}"
    return ""


def _build_offline_answer(query: str, hits: list[dict[str, Any]], tool_calls: list[dict[str, Any]]) -> str:
    if not hits:
        return "在当前 408 知识库中未检索到足够相关的条目，请尝试补充关键词或题号（如 2025 年第 26 题）。"

    lines: list[str] = []
    top = hits[0]
    lines.append(f"依据最相关资料 [{top['id']}]（{top['title']}）：")
    if top.get("prompt"):
        lines.append(f"题意：{top['prompt']}")
    if top.get("steps"):
        lines.append("分步解析：")
        for i, step in enumerate(top["steps"], start=1):
            lines.append(f"{i}. {step}")
    else:
        lines.append(top.get("body", ""))

    for call in tool_calls:
        summary = format_tool_summary(call)
        if summary:
            lines.append("")
            lines.append(summary)

    if len(hits) > 1:
        refs = "、".join(f"[{h['id']}] {h['topic']}" for h in hits[1:3])
        lines.append("")
        lines.append(f"延伸参考：{refs}")
    return "\n".join(lines)


def _call_openai_chat(
    messages: list[dict[str, Any]],
    *,
    base_url: str,
    model: str,
    key_env: str = "OPENAI_API_KEY",
    tools: list[dict[str, Any]] | None = None,
    timeout: int = 60,
) -> dict[str, Any]:
    """调用任意 OpenAI 兼容 /chat/completions 接口（禁重定向，仅从环境变量读取密钥）。"""
    api_key = os.getenv(key_env)
    if not api_key:
        raise ValueError(f"缺少环境变量 {key_env}")
    u = urlsplit(base_url.rstrip("/"))
    if u.scheme == "http" and u.hostname not in ("localhost", "127.0.0.1", "::1"):
        raise ValueError("仅本机回环地址允许 HTTP")
    cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    body: dict[str, Any] = {"model": model, "messages": messages, "temperature": 0.2}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = "auto"

    conn = cls(u.hostname, u.port, timeout=timeout)
    try:
        conn.request(
            "POST",
            u.path.rstrip("/") + "/chat/completions",
            body=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
        )
        res = conn.getresponse()
        raw = res.read()
        if res.status != 200:
            raise RuntimeError(f"Chat 接口失败: HTTP {res.status}")
        return json.loads(raw.decode("utf-8"))
    finally:
        conn.close()


class CS408Assistant:
    """串联 检索 -> 重排 -> 工具路由 -> 引用式作答。"""

    def __init__(self, retriever: HybridRetriever):
        self.retriever = retriever
        self.corpus_by_id = {d["id"]: d for d in retriever.docs}

    def ask(
        self,
        query: str,
        *,
        mode: str = "hybrid_rerank",
        top_k: int = 5,
        live: bool = False,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        key_env: str = "OPENAI_API_KEY",
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        ret = self.retriever.retrieve(query, mode=mode, top_k=top_k)
        hits = ret["hits"]
        # Single shared characters alone are weak evidence for an extractive answer.
        if not live and not normalize_exam_id(query):
            terms = {t for t in tokenize(expand_query_terms(query)) if len(t) >= 2}
            terms -= {"如何","怎么","为什么","有多","多大","要多","列出","写一","多少","举例","给出","解答","计算"}
            def supported(doc):
                title = set(tokenize(doc["topic"] + " " + doc.get("chapter", "")))
                matches = terms.intersection(tokenize(doc["body"]))
                return bool(terms & title or len(matches) >= 2 or any(t.isascii() for t in matches))

            if not any(supported(doc) for doc in hits):
                hits = []
        tool_calls = route_and_execute(query, hits, self.corpus_by_id) if hits else []

        if live:
            context = "\n\n".join(
                f"[{h['id']}] {h['title']}\n{h['body']}" for h in hits[:4]
            )
            messages: list[dict[str, Any]] = [
                {
                    "role": "system",
                    "content": (
                        "你是考研 408 助教。严格依据给定的真题/笔记引用作答，"
                        "涉及页面置换、银行家算法或磁盘调度计算时优先调用工具验证，"
                        "并在回答中注明来源编号（如 [exam:2025-26]）。"
                    ),
                },
                {"role": "user", "content": f"问题：{query}\n\n检索资料：\n{context}"},
            ]
            first = _call_openai_chat(
                messages, base_url=base_url, model=model, key_env=key_env, tools=TOOLS_SCHEMA
            )
            msg = first["choices"][0]["message"]
            live_calls: list[dict[str, Any]] = []
            if msg.get("tool_calls"):
                messages.append(msg)
                for tc in msg["tool_calls"]:
                    fn = tc["function"]["name"]
                    args = json.loads(tc["function"]["arguments"])
                    out = execute_tool(fn, args, self.corpus_by_id)
                    live_calls.append({"tool": fn, "args": args, "output": out})
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": json.dumps(out, ensure_ascii=False),
                        }
                    )
                second = _call_openai_chat(
                    messages, base_url=base_url, model=model, key_env=key_env
                )
                answer = second["choices"][0]["message"]["content"]
                tool_calls = live_calls
            else:
                answer = msg.get("content", "")
            provider = "live_openai_compatible"
        else:
            answer = _build_offline_answer(query, hits, tool_calls)
            provider = "offline_grounded"

        total_ms = round((time.perf_counter() - t0) * 1000, 3)
        citations = [
            {
                "id": h["id"],
                "title": h["title"],
                "subject": h["subject"],
                "chapter": h["chapter"],
                "score": h["score"],
                "lab_url": h["lab_url"],
                "runnable": h.get("run_params") is not None,
            }
            for h in hits
        ]
        return {
            "query": query,
            "mode": mode,
            "provider": provider,
            "latency_ms": total_ms,
            "retrieval_ms": ret["latency_ms"],
            "answer": answer,
            "tool_calls": tool_calls,
            "citations": citations,
        }
