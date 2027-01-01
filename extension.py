"""Optional local neural comparison and reproducible extractive checks."""

from assistant import CS408Assistant
from retriever import OpenAIEmbeddingIndex


def configure(engine, embedding, cross):
    if embedding:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(embedding, local_files_only=True)
        vectors = model.encode(
            [OpenAIEmbeddingIndex._doc_text(d) for d in engine.docs],
            normalize_embeddings=True,
        )

        class Index:
            def search(self, query, top_k):
                scores = vectors @ model.encode(query, normalize_embeddings=True)
                return [(int(i), float(scores[i])) for i in (-scores).argsort()[:top_k]]

        engine.vector = Index()
    if cross:
        from sentence_transformers import CrossEncoder

        ranker = CrossEncoder(cross, local_files_only=True)

        def rerank(query, candidates, *, top_k, vec_scores):
            ids = [i for i, _ in candidates]
            scores = ranker.predict(
                [(query, OpenAIEmbeddingIndex._doc_text(engine.docs[i])) for i in ids]
            )
            return sorted(zip(ids, map(float, scores)), key=lambda t: -t[1])[:top_k]

        engine._rerank = rerank


def quality(engine, cases):
    bot = CS408Assistant(engine)
    questions = [q for q in cases if q.get("fact")]
    cited = facts = 0
    for q in questions:
        out = bot.ask(q["query"], top_k=1)
        cited += bool(
            out["citations"] and out["citations"][0]["id"] in q["expected_ids"]
        )
        facts += q["fact"] in out["answer"]
    outside = [
        "明天上海天气如何",
        "给我写一首七言诗",
        "怎么烤吐司",
        "木星有多大",
        "法语早安怎么说",
        "列出五种恐龙",
        "如何养兰花",
        "杭州旅游攻略",
    ]
    refused = sum("未检索到足够" in bot.ask(q)["answer"] for q in outside)
    return f"离线回答 · 首引正确 {cited}/{len(questions)}，参考末步原文匹配 {facts}/{len(questions)}（抽取代理指标，未判定全文事实），域外拒答 {refused}/{len(outside)}。"
