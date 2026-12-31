"""CS408 RAG 检索引擎：BM25 + 局部向量余弦 + RRF 融合 + 重排（支持可选 OpenAI 兼容 Embedding）。"""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

STOP_WORDS = {
    "的",
    "了",
    "是",
    "在",
    "和",
    "与",
    "或",
    "为",
    "有",
    "将",
    "从",
    "到",
    "对",
    "中",
    "上",
    "下",
    "及",
    "等",
    "并",
    "且",
    "而",
    "但",
    "若",
    "如",
    "则",
    "其",
    "该",
    "这",
    "那",
    "某",
    "个",
    "种",
    "条",
    "道",
    "题",
    "吗",
    "呢",
    "啊",
    "吧",
    "怎么",
    "如何",
    "什么",
    "为什么",
    "请问",
    "帮我",
    "一下",
    "一个",
    "可以",
    "哪些",
    "哪个",
    "多少",
    "计算",
    "解释",
    "说明",
    "区别",
    "过程",
    "方法",
}

# 领域同义词/口语表达展开（仅用于语义召回扩展，不改变 BM25 字面匹配）。
SYNONYMS: list[tuple[str, list[str]]] = [
    ("belady", ["页框增多", "页框增加", "页框多了", "缺页反而", "belady异常", "贝拉迪"]),
    ("快重传", ["三个重复", "重复确认", "三个一样", "三次重复", "3个ack", "重复ack"]),
    ("拥塞控制", ["慢开始", "拥塞避免", "快恢复", "cwnd", "ssthresh"]),
    ("银行家", ["安全序列", "避免死锁", "不安全状态", "work", "need"]),
    ("流水线", ["冒险", "旁路", "转发", "清空", "flush", "停顿", "stall", "五级"]),
    ("分支预测", ["误判", "猜错", "1位预测", "2位预测", "饱和计数器", "跳转"]),
    ("路由聚合", ["超网", "合并路由", "减少表项", "cidr", "最长前缀"]),
    ("循环队列", ["环形队列", "环形数组", "队满", "队空", "front", "rear"]),
    ("哈夫曼", ["最优二叉树", "带权路径长度", "wpl", "前缀编码"]),
    ("关键路径", ["aoe", "最早发生", "最迟发生", "工期"]),
    ("lru", ["最近最久未使用", "淘汰旧页", "最久未用"]),
    ("fifo", ["先进先出", "队列置换", "最早调入"]),
    ("sstf", ["最短寻道", "磁臂黏着", "最近磁道"]),
    ("ieee754", ["浮点数", "阶码", "尾数", "规格化", "移码"]),
    ("kmp", ["next数组", "模式匹配", "前缀函数", "串匹配"]),
    ("dijkstra", ["最短路径", "单源最短", "松弛"]),
    ("系统调用", ["trap", "陷入", "用户态", "内核态", "特权指令"]),
    ("dma", ["直接内存访问", "窃取总线", "周期挪用"]),
    ("inode", ["索引结点", "硬链接", "间接寻址", "文件最大"]),
    ("分片", ["mtu", "mf", "片偏移", "ipv4"]),
    ("堆", ["大顶堆", "小顶堆", "建堆", "筛选", "heap"]),
    ("cache", ["高速缓存", "组相联", "直接映射", "标记位", "缺失率"]),
    ("虚拟地址", ["页表", "页目录", "物理地址", "偏移量", "快表", "tlb"]),
    ("信号量", ["p/v", "pv操作", "生产者消费者", "互斥", "同步"]),
    ("管程", ["条件变量", "wait", "signal", "唤醒"]),
    ("死锁", ["循环等待", "必要条件", "占有并等待", "解除死锁"]),
    ("散列", ["哈希", "hash", "线性探测", "平方探测", "拉链法", "装填因子"]),
    ("磁盘调度", ["寻道", "scan", "c-scan", "电梯算法", "柱面"]),
    ("滑动窗口", ["gbn", "sr", "后退n帧", "选择重传", "信道利用率"]),
    ("三次握手", ["syn", "ack", "四次挥手", "time_wait", "连接建立"]),
    ("tcp", ["报文段", "序号", "确认号", "流量控制", "rwnd"]),
    ("dns", ["域名解析", "递归查询", "迭代查询", "缓存"]),
    ("http", ["持久连接", "流水线", "非持久", "rtt"]),
    ("时间片", ["轮转", "rr", "响应时间", "上下文切换"]),
    ("进程调度", ["fcfs", "sjf", "周转时间", "优先级", "反馈队列"]),
    ("小端", ["大端", "端序", "字节序", "对齐"]),
    ("补码", ["原码", "反码", "溢出", "有符号", "无符号"]),
    ("b树", ["b+树", "阶数", "分裂", "关键字"]),
    ("排序", ["快排", "归并", "堆排", "插入排序", "希尔", "稳定性"]),
    ("图", ["邻接矩阵", "邻接表", "拓扑排序", "mst", "prim", "kruskal"]),
]

EXAM_ID_RE = re.compile(r"(20\d{2})\s*(?:年\s*(?:第\s*)?|[-/])\s*(\d{1,2})(?:\s*题)?")
ASCII_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_./+-]*|\d+(?:\.\d+)?")
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def normalize_exam_id(text: str) -> str | None:
    """从查询中抽取标准题号，如 '2025 年第 26 题' -> '2025-26'。"""
    m = EXAM_ID_RE.search(text)
    if not m:
        return None
    year, num = int(m.group(1)), int(m.group(2))
    if 2017 <= year <= 2026 and 1 <= num <= 47:
        return f"{year}-{num}"
    return None


def tokenize(text: str, *, include_bigrams: bool = True, drop_stop: bool = True) -> list[str]:
    """面向 408 混合语料的轻量分词：英文/公式/数字 + 中文单字与双字词。"""
    lowered = text.lower().replace("ieee 754", "ieee754").replace("c-scan", "cscan")
    tokens: list[str] = []

    for tok in ASCII_TOKEN_RE.findall(lowered):
        tok = tok.strip("._-/+")
        if not tok:
            continue
        tokens.append(tok)

    for run in CJK_RUN_RE.findall(lowered):
        if len(run) == 1:
            if not drop_stop or run not in STOP_WORDS:
                tokens.append(run)
            continue
        if include_bigrams:
            for i in range(len(run) - 1):
                bg = run[i : i + 2]
                if not drop_stop or bg not in STOP_WORDS:
                    tokens.append(bg)
        for ch in run:
            if not drop_stop or ch not in STOP_WORDS:
                tokens.append(ch)
    return tokens


def expand_query_terms(text: str) -> str:
    """为向量召回补充领域同义词/核心术语。"""
    lowered = text.lower().replace("ieee 754", "ieee754")
    extras: list[str] = []
    for canonical, aliases in SYNONYMS:
        if canonical in lowered or any(a in lowered for a in aliases):
            extras.append(canonical)
            extras.extend(aliases[:4])
    if not extras:
        return text
    return text + " " + " ".join(extras)


def char_ngrams(text: str) -> list[str]:
    """生成用于局部语义余弦相似度的字符 n-gram（2/3-gram + ASCII 词）。"""
    compact = re.sub(r"\s+", "", text.lower().replace("ieee 754", "ieee754"))
    grams: list[str] = []
    for tok in ASCII_TOKEN_RE.findall(text.lower()):
        grams.append(f"w:{tok}")
    for n in (2, 3):
        if len(compact) >= n:
            for i in range(len(compact) - n + 1):
                grams.append(compact[i : i + n])
    return grams


class BM25Index:
    """Okapi BM25 倒排索引。"""

    def __init__(self, docs: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n_docs = len(docs)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_lens: list[int] = []

        for idx, doc in enumerate(docs):
            # 标题、主题、题号适当加权，但保持简洁可控
            exam_tag = f"{doc['year']}-{doc['number']} {doc['year']}年{doc['number']}题" if doc["year"] else ""
            raw = " ".join(
                [
                    doc.get("subject", ""),
                    doc.get("chapter", ""),
                    doc.get("topic", ""),
                    doc.get("topic", ""),
                    exam_tag,
                    doc.get("prompt", ""),
                    doc.get("body", ""),
                ]
            )
            toks = tokenize(raw)
            self.doc_lens.append(len(toks))
            counts = Counter(toks)
            for term, tf in counts.items():
                self.postings[term].append((idx, tf))

        self.avg_len = sum(self.doc_lens) / max(1, self.n_docs)
        self.idf = {
            term: math.log(1.0 + (self.n_docs - len(plist) + 0.5) / (len(plist) + 0.5))
            for term, plist in self.postings.items()
        }

    def search(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        q_toks = tokenize(query)
        if not q_toks:
            return []
        scores: dict[int, float] = defaultdict(float)
        q_counts = Counter(q_toks)
        for term, q_tf in q_counts.items():
            plist = self.postings.get(term)
            if not plist:
                continue
            idf = self.idf[term]
            q_weight = 1.0 + math.log(q_tf)
            for idx, tf in plist:
                dl = self.doc_lens[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avg_len)
                scores[idx] += idf * q_weight * (tf * (self.k1 + 1.0)) / denom
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return ranked[:top_k]


class LocalVectorIndex:
    """零依赖局部向量余弦索引：sublinear TF-IDF char n-gram + 同义词扩展。"""

    def __init__(self, docs: list[dict[str, Any]]):
        self.n_docs = len(docs)
        self.doc_vecs: list[dict[str, float]] = []
        df: Counter[str] = Counter()
        doc_tfs: list[Counter[str]] = []

        for doc in docs:
            text = " ".join(
                [
                    doc.get("subject", ""),
                    doc.get("chapter", ""),
                    doc.get("topic", ""),
                    doc.get("prompt", ""),
                    doc.get("body", ""),
                ]
            )
            expanded = expand_query_terms(text)
            tf = Counter(char_ngrams(expanded))
            doc_tfs.append(tf)
            for g in tf:
                df[g] += 1

        self.idf = {g: math.log((1.0 + self.n_docs) / (1.0 + c)) + 1.0 for g, c in df.items()}
        for tf in doc_tfs:
            vec = {g: (1.0 + math.log(c)) * self.idf[g] for g, c in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.doc_vecs.append({g: v / norm for g, v in vec.items()})

    def search(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        expanded = expand_query_terms(query)
        q_tf = Counter(char_ngrams(expanded))
        if not q_tf:
            return []
        q_vec = {
            g: (1.0 + math.log(c)) * self.idf[g]
            for g, c in q_tf.items()
            if g in self.idf
        }
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        q_vec = {g: v / q_norm for g, v in q_vec.items()}

        scored: list[tuple[int, float]] = []
        for idx, d_vec in enumerate(self.doc_vecs):
            if len(q_vec) < len(d_vec):
                dot = sum(w * d_vec.get(g, 0.0) for g, w in q_vec.items())
            else:
                dot = sum(w * q_vec.get(g, 0.0) for g, w in d_vec.items())
            if dot > 0:
                scored.append((idx, dot))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


class OpenAIEmbeddingIndex:
    """可选的 OpenAI 兼容 /embeddings 向量索引（带本地 JSON 缓存，禁重定向）。"""

    def __init__(
        self,
        docs: list[dict[str, Any]],
        *,
        base_url: str,
        model: str,
        key_env: str = "OPENAI_API_KEY",
        cache_path: Path | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.key_env = key_env
        self.cache_path = cache_path
        self.cache: dict[str, list[float]] = {}
        if cache_path and cache_path.exists():
            self.cache = json.loads(cache_path.read_text(encoding="utf-8"))
        self.doc_vecs = self._embed_batch([self._doc_text(d) for d in docs])

    @staticmethod
    def _doc_text(doc: dict[str, Any]) -> str:
        return f"{doc['title']}\n{doc.get('prompt','')}\n{doc.get('body','')}"[:2000]

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        api_key = os.getenv(self.key_env)
        if not api_key:
            raise ValueError(f"缺少环境变量 {self.key_env}")
        missing: list[str] = []
        keys = [hashlib.sha256(f"{self.model}:{t}".encode()).hexdigest()[:24] for t in texts]
        for k, t in zip(keys, texts):
            if k not in self.cache and t not in missing:
                missing.append(t)

        if missing:
            u = urlsplit(self.base_url)
            if u.scheme not in ("https", "http") or not u.hostname:
                raise ValueError("EMBEDDING base_url 无效")
            if u.scheme == "http" and u.hostname not in ("localhost", "127.0.0.1", "::1"):
                raise ValueError("仅本机回环地址允许 HTTP")
            cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
            path = u.path.rstrip("/") + "/embeddings"
            for i in range(0, len(missing), 32):
                chunk = missing[i : i + 32]
                payload = json.dumps({"model": self.model, "input": chunk}).encode("utf-8")
                conn = cls(u.hostname, u.port, timeout=45)
                try:
                    conn.request(
                        "POST",
                        path,
                        body=payload,
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": f"Bearer {api_key}",
                        },
                    )
                    res = conn.getresponse()
                    raw = res.read()
                    if res.status != 200:
                        raise RuntimeError(f"Embedding 请求失败: HTTP {res.status}")
                    data = json.loads(raw.decode("utf-8"))
                    for t, item in zip(chunk, data["data"]):
                        ck = hashlib.sha256(f"{self.model}:{t}".encode()).hexdigest()[:24]
                        self.cache[ck] = item["embedding"]
                finally:
                    conn.close()
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(json.dumps(self.cache), encoding="utf-8")
        return [self.cache[k] for k in keys]

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1.0
        nb = math.sqrt(sum(y * y for y in b)) or 1.0
        return dot / (na * nb)

    def search(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        q_vec = self._embed_batch([query])[0]
        scored = [(i, self._cosine(q_vec, dv)) for i, dv in enumerate(self.doc_vecs)]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]


def rrf_fuse(
    rankings: list[list[tuple[int, float]]],
    k: int = 60,
    weights: list[float] | None = None,
) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion：把多路召回的排名融合成统一分数。"""
    if weights is None:
        weights = [1.0] * len(rankings)
    fused: dict[int, float] = defaultdict(float)
    for weight, ranking in zip(weights, rankings):
        for rank, (doc_idx, _score) in enumerate(ranking, start=1):
            fused[doc_idx] += weight / (k + rank)
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)


class HybridRetriever:
    """统一检索入口：支持 bm25 / vector / hybrid_rrf / hybrid_rerank 四种模式。"""

    MODES = ("bm25", "vector", "hybrid_rrf", "hybrid_rerank")

    def __init__(self, docs: list[dict[str, Any]], vector_index: Any | None = None):
        self.docs = docs
        self.by_id = {d["id"]: i for i, d in enumerate(docs)}
        self.bm25 = BM25Index(docs)
        self.vector = vector_index if vector_index is not None else LocalVectorIndex(docs)

    @classmethod
    def from_corpus(cls, corpus_path: Path, vector_index: Any | None = None) -> "HybridRetriever":
        data = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
        return cls(data["documents"], vector_index=vector_index)

    def _rerank(
        self,
        query: str,
        candidates: list[tuple[int, float]],
        top_k: int,
        vec_scores: dict[int, float] | None = None,
    ) -> list[tuple[int, float]]:
        """轻量多特征重排：题号精确命中 + 向量余弦保留 + 主题/章节对齐 + 意图匹配。"""
        exam_id = normalize_exam_id(query)
        q_lower = query.lower()
        q_bigrams = {
            tok for tok in tokenize(query, include_bigrams=True) if len(tok) >= 2
        }
        expanded_terms = {
            tok for tok in tokenize(expand_query_terms(query), include_bigrams=True) if len(tok) >= 2
        }
        want_note = any(w in q_lower for w in ("是什么", "叫什么", "概念", "定义", "区别", "笔记", "原理"))
        want_run = (not want_note) and any(
            w in q_lower for w in ("推演", "模拟", "演示", "参数", "计算", "算一下", "缺页")
        )
        vmap = vec_scores or {}

        reranked: list[tuple[int, float]] = []
        for idx, base_score in candidates:
            doc = self.docs[idx]
            score = base_score * 10.0 + 0.8 * vmap.get(idx, 0.0)

            # 1) 精确题号匹配
            if exam_id and doc["id"] == f"exam:{exam_id}":
                score += 5.0
            elif exam_id and doc["year"] == int(exam_id.split("-")[0]):
                score += 0.12

            # 2) 主题 / 章节 / 正文覆盖率
            topic_text = f"{doc.get('topic','')} {doc.get('chapter','')} {doc.get('subject','')}".lower()
            full_text = f"{topic_text} {doc.get('prompt','')} {doc.get('body','')}".lower()
            if q_bigrams:
                topic_hits = sum(1 for t in q_bigrams if t in topic_text)
                full_hits = sum(1 for t in q_bigrams if t in full_text)
                score += 0.35 * (topic_hits / len(q_bigrams))
                score += 0.25 * (full_hits / len(q_bigrams))
            if expanded_terms:
                exp_topic_hits = sum(1 for t in expanded_terms if t in topic_text)
                exp_body_hits = sum(1 for t in expanded_terms if t in full_text)
                score += 0.16 * (exp_topic_hits / len(expanded_terms))
                score += 0.18 * (exp_body_hits / len(expanded_terms))

            # 3) 意图与文档类型匹配
            if want_run and doc.get("run_params") is not None:
                score += 0.14
            if want_note and doc.get("kind") == "note":
                score += 0.08
            elif not want_note and doc.get("kind") == "exam":
                score += 0.04

            # 4) 题目年份与题号出现在查询中（如 "2025 26"）
            if doc["year"] and str(doc["year"]) in q_lower:
                score += 0.08
            reranked.append((idx, score))

        reranked.sort(key=lambda item: item[1], reverse=True)
        return reranked[:top_k]

    def retrieve(
        self,
        query: str,
        *,
        mode: str = "hybrid_rerank",
        top_k: int = 5,
        recall_k: int = 24,
    ) -> dict[str, Any]:
        if mode not in self.MODES:
            raise ValueError(f"不支持的检索模式: {mode}")
        t0 = time.perf_counter()

        bm25_hits = self.bm25.search(query, top_k=recall_k) if mode != "vector" else []
        vec_hits = self.vector.search(query, top_k=recall_k) if mode != "bm25" else []

        if mode == "bm25":
            final = bm25_hits[:top_k]
        elif mode == "vector":
            final = vec_hits[:top_k]
        elif mode == "hybrid_rrf":
            final = rrf_fuse([bm25_hits, vec_hits], k=60, weights=[1.0, 1.0])[:top_k]
        else:
            fused = rrf_fuse([bm25_hits, vec_hits], k=60, weights=[1.0, 1.0])[:recall_k]
            seen = {idx for idx, _ in fused}
            # 确保双路召回各自头部候选均能进入重排阶段，不被单路缺失提前丢弃
            for src in (bm25_hits[:8], vec_hits[:8]):
                for rank, (idx, _) in enumerate(src, start=1):
                    if idx not in seen:
                        fused.append((idx, 1.0 / (60 + rank)))
                        seen.add(idx)
            # 生产级元数据路由：若查询含明确题号（如 2025-26），确保对应条目进入重排候选池
            eid = normalize_exam_id(query)
            if eid:
                target_idx = self.by_id.get(f"exam:{eid}")
                if target_idx is not None and target_idx not in seen:
                    fused.append((target_idx, 0.015))
            final = self._rerank(query, fused, top_k=top_k, vec_scores=dict(vec_hits))

        latency_ms = round((time.perf_counter() - t0) * 1000, 3)
        results = []
        for rank, (idx, score) in enumerate(final, start=1):
            doc = dict(self.docs[idx])
            doc["rank"] = rank
            doc["score"] = round(score, 4)
            results.append(doc)

        return {
            "mode": mode,
            "query": query,
            "latency_ms": latency_ms,
            "candidates": {
                "bm25": len(bm25_hits),
                "vector": len(vec_hits),
            },
            "hits": results,
        }
