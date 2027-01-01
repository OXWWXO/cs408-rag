# 更新日志

## v1.1.0 · 2027-01-01 · 100 题开发集和 200 题独立目标集

打开报告底部的「检索轨迹」，切换问题，比较四种模式的前五条文档。✓ 表示命中期望文档。100 题开发集的混合重排 Hit@5 为 100%，宏平均 Recall@5 为 96.9%。16 题有多个可接受目标，后者会衡量这些目标被覆盖的程度。

独立目标集固定在 `data/holdout.json`。70 条单字替换、50 条题名截断、40 条跨科组合、40 条题号定位均由语料合成，目标 ID 与开发集隔离。标题重合度高，适合回归检查，不能代表用户真实问题。报告另对 160 个单目标回答检查首引与参考解析末步的原文匹配，全文事实仍需人工核验。离线回答增加关键词证据检查后，8 个域外探针中的拒答由 0 次增至 7 次。这些探针已用于调试，不是独立泛化评测。

可选对照实验需安装 `sentence-transformers>=4` 并准备可信的本地模型目录。分别运行 `python eval.py --embedding ./models/bge-m3 --output neural-report/vector` 和 `python eval.py --embedding ./models/bge-m3 --cross ./models/bge-reranker-v2-m3 --output neural-report/cross`。模型只从本地加载。对比两份报告中的 hybrid_rerank 行，单独观察重排变化。仓库随附报告使用默认 TF-IDF 和规则重排。
