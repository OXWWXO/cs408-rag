"""CS408 RAG 单元测试与端到端回归测试（零外部 API 依赖）。"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from assistant import CS408Assistant
from eval import build_eval_set, run_eval
from retriever import HybridRetriever, normalize_exam_id, rrf_fuse, tokenize
from tools import (
    TOOLS_SCHEMA,
    banker_safety,
    disk_schedule,
    route_and_execute,
    simulate_page_replacement,
)

CORPUS_PATH = ROOT / "data" / "corpus.json"


class CS408RagTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
        cls.docs = cls.raw["documents"]
        cls.retriever = HybridRetriever(cls.docs)
        cls.assistant = CS408Assistant(cls.retriever)

    def test_corpus_counts(self) -> None:
        self.assertEqual(self.raw["counts"]["total"], 570)
        self.assertEqual(self.raw["counts"]["exams"], 470)
        self.assertEqual(self.raw["counts"]["notes"], 100)
        self.assertEqual(self.raw["counts"]["runnable_exams"], 48)

    def test_tokenize_and_exam_id(self) -> None:
        self.assertEqual(normalize_exam_id("2025 年第 26 题 LRU 怎么算"), "2025-26")
        self.assertEqual(normalize_exam_id("帮我看 2019-29"), "2019-29")
        self.assertIsNone(normalize_exam_id("页框多了缺页反而增加"))
        toks = tokenize("IEEE 754 浮点数 2025")
        self.assertIn("ieee754", toks)
        self.assertIn("2025", toks)
        self.assertIn("浮点", toks)

    def test_rrf_fuse_orders_shared_hit_first(self) -> None:
        fused = rrf_fuse([[(10, 5.0), (20, 4.0)], [(20, 0.9), (30, 0.8)]], k=60)
        self.assertEqual(fused[0][0], 20)

    def test_page_replacement_known_exams_and_belady(self) -> None:
        # 2025-26: 预装 0,1,2，共 13 次访问 -> 6 次缺页，6/13 = 46.2%
        r25 = simulate_page_replacement(
            [0, 1, 2, 0, 5, 1, 4, 3, 0, 2, 3, 2, 0], 3, "LRU", preload=[0, 1, 2]
        )
        self.assertEqual(r25["faults"], 6)
        self.assertEqual(r25["replacements"], 6)
        self.assertEqual(r25["fault_rate"], 46.2)

        # 2019-29: 空框 4 个 -> 9 次缺页，5 次置换
        r19 = simulate_page_replacement([0, 1, 2, 7, 0, 5, 3, 5, 0, 2, 7, 6], 4, "LRU")
        self.assertEqual(r19["faults"], 9)
        self.assertEqual(r19["replacements"], 5)

        # Belady 异常：3 框 FIFO 9 次缺页 < 4 框 FIFO 10 次缺页
        seq = [1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5]
        self.assertEqual(simulate_page_replacement(seq, 3, "FIFO")["faults"], 9)
        self.assertEqual(simulate_page_replacement(seq, 4, "FIFO")["faults"], 10)

    def test_banker_and_disk_known_exams(self) -> None:
        unsafe = banker_safety([1], [[2], [1], [0]], [[4], [3], [1]])
        self.assertFalse(unsafe["safe"])

        safe = banker_safety([1, 0], [[2, 3], [2, 1], [1, 2]], [[4, 4], [3, 1], [3, 4]])
        self.assertTrue(safe["safe"])
        self.assertEqual(safe["sequence"], ["P2", "P1", "P3"])

        disk = disk_schedule([100, 60, 101, 110], 85, "SSTF")
        self.assertEqual(disk["order"], [100, 101, 110, 60])
        self.assertEqual(disk["total_seek"], 15 + 1 + 9 + 50)

    def test_end_to_end_ask_with_tool_and_citations(self) -> None:
        res = self.assistant.ask("2025 年第 26 题 LRU 缺页怎么算", mode="hybrid_rerank")
        self.assertEqual(res["provider"], "offline_grounded")
        self.assertEqual(res["citations"][0]["id"], "exam:2025-26")
        self.assertIn("缺页 6 次", res["answer"])
        self.assertIn("46.2%", res["answer"])
        tool_names = [c["tool"] for c in res["tool_calls"]]
        self.assertIn("simulate_page_replacement", tool_names)
        self.assertIn("lookup_exam_lab", tool_names)

    def test_semantic_query_and_tool_schema(self) -> None:
        res = self.retriever.retrieve("页框增加以后缺页率反而上升的现象叫什么", mode="hybrid_rerank")
        ids = [h["id"] for h in res["hits"]]
        self.assertTrue(any("Belady" in h["body"] or "belady" in h["body"].lower() for h in res["hits"]))
        self.assertGreaterEqual(len(TOOLS_SCHEMA), 4)
        for item in TOOLS_SCHEMA:
            self.assertEqual(item["type"], "function")
            self.assertIn("name", item["function"])
            self.assertIn("parameters", item["function"])
        self.assertTrue(ids)

    def test_offline_refuses_unrelated_text(self):
        from assistant import CS408Assistant
        bot = CS408Assistant(self.retriever)
        self.assertFalse(bot.ask("烤面包要多少黄油")["citations"])
        self.assertTrue(bot.ask("LRU 缺页次数")["citations"])

    def test_eval_pipeline_metrics_valid(self) -> None:
        eval_set = build_eval_set(self.docs, seed=42)
        self.assertEqual(len(eval_set), 100)
        report = run_eval(self.retriever, eval_set)
        self.assertEqual(report["tools"]["passed"], report["tools"]["total"])
        for mode in HybridRetriever.MODES:
            m = report["modes"][mode]
            self.assertLessEqual(m["recall_at_1"], m["recall_at_3"])
            self.assertLessEqual(m["recall_at_3"], m["recall_at_5"])
            self.assertGreater(m["recall_at_5"], 50.0)
            self.assertLessEqual(m["recall_at_5"],m["hit_at_5"])
        self.assertLess(report["modes"]["bm25"]["recall_at_5"], report["modes"]["bm25"]["hit_at_5"])


if __name__ == "__main__":
    unittest.main()
