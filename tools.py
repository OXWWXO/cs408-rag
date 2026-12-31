"""CS408 确定性工具层（Tool Calling）：避免大模型心算出错，并支持 OpenAI Function Calling Schema。"""

from __future__ import annotations

import re
from typing import Any

# OpenAI Chat Completions 兼容的工具定义（供 --live 模式直接挂载 Function Calling）。
TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "simulate_page_replacement",
            "description": "精确模拟 FIFO / LRU / OPT 页面置换算法，输出每一步的页框状态、缺页次数、置换次数与缺页率。",
            "parameters": {
                "type": "object",
                "properties": {
                    "pages": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "页面访问序列，例如 [0,1,2,0,5,1,4,3,0,2,3,2,0]",
                    },
                    "frames": {"type": "integer", "minimum": 1, "maximum": 16},
                    "algo": {"type": "string", "enum": ["LRU", "FIFO", "OPT"]},
                    "preload": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "初始已装入内存的页号列表，默认为空",
                    },
                },
                "required": ["pages", "frames", "algo"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "banker_safety",
            "description": "执行银行家算法安全性检查，返回是否存在安全序列及逐步 Work 变化。",
            "parameters": {
                "type": "object",
                "properties": {
                    "available": {"type": "array", "items": {"type": "integer"}},
                    "allocation": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "integer"}},
                    },
                    "max_need": {
                        "type": "array",
                        "items": {"type": "array", "items": {"type": "integer"}},
                    },
                },
                "required": ["available", "allocation", "max_need"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "disk_schedule",
            "description": "计算 FCFS / SSTF 磁盘调度顺序与总寻道长度。",
            "parameters": {
                "type": "object",
                "properties": {
                    "requests": {"type": "array", "items": {"type": "integer"}},
                    "head": {"type": "integer"},
                    "algo": {"type": "string", "enum": ["FCFS", "SSTF"]},
                },
                "required": ["requests", "head", "algo"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_exam_lab",
            "description": "查询真题对应的 CS408 Lab 在线推演直达链接。",
            "parameters": {
                "type": "object",
                "properties": {"exam_id": {"type": "string", "description": "如 2025-26"}},
                "required": ["exam_id"],
            },
        },
    },
]


def simulate_page_replacement(
    pages: list[int],
    frames: int,
    algo: str = "LRU",
    preload: list[int] | None = None,
) -> dict[str, Any]:
    """精确模拟页面置换：区分装入空框与淘汰旧页。"""
    if frames < 1 or not pages:
        raise ValueError("页框数须 >= 1 且访问序列非空")
    algo = algo.upper()
    if algo not in ("LRU", "FIFO", "OPT"):
        raise ValueError(f"不支持的置换算法: {algo}")

    preload_list = list(preload or [])
    if len(preload_list) > frames or len(set(preload_list)) != len(preload_list):
        raise ValueError("预装页重复或超过页框数")

    mem: list[int] = list(preload_list)
    fifo_queue: list[int] = list(preload_list)
    lru_order: list[int] = list(preload_list)  # 左边最久未用，右边最近使用

    faults = 0
    replacements = 0
    steps: list[dict[str, Any]] = []

    for i, page in enumerate(pages):
        hit = page in mem
        evicted: int | None = None
        if hit:
            if algo == "LRU":
                lru_order.remove(page)
                lru_order.append(page)
        else:
            faults += 1
            if len(mem) < frames:
                mem.append(page)
                fifo_queue.append(page)
                lru_order.append(page)
            else:
                replacements += 1
                if algo == "FIFO":
                    evicted = fifo_queue.pop(0)
                    fifo_queue.append(page)
                elif algo == "LRU":
                    evicted = lru_order.pop(0)
                    lru_order.append(page)
                else:  # OPT
                    future = pages[i + 1 :]
                    victim = max(
                        mem,
                        key=lambda p: (future.index(p) if p in future else float("inf")),
                    )
                    evicted = victim
                mem[mem.index(evicted)] = page

        steps.append(
            {
                "step": i + 1,
                "page": page,
                "hit": hit,
                "evicted": evicted,
                "frames": list(mem),
            }
        )

    return {
        "algo": algo,
        "frames_count": frames,
        "preload": preload_list,
        "total_accesses": len(pages),
        "faults": faults,
        "replacements": replacements,
        "fault_rate": round(faults / len(pages) * 100, 1),
        "steps": steps,
    }


def banker_safety(
    available: list[int],
    allocation: list[list[int]],
    max_need: list[list[int]],
) -> dict[str, Any]:
    """银行家算法安全性检查。"""
    n = len(allocation)
    m = len(available)
    if n == 0 or len(max_need) != n:
        raise ValueError("allocation 与 max_need 行数必须一致且非空")
    need = [[max_need[i][j] - allocation[i][j] for j in range(m)] for i in range(n)]
    work = list(available)
    finish = [False] * n
    seq: list[str] = []
    trace: list[dict[str, Any]] = []

    while True:
        found = False
        for i in range(n):
            if not finish[i] and all(need[i][j] <= work[j] for j in range(m)):
                before = list(work)
                work = [work[j] + allocation[i][j] for j in range(m)]
                finish[i] = True
                name = f"P{i + 1}"
                seq.append(name)
                trace.append(
                    {
                        "process": name,
                        "need": need[i],
                        "alloc": allocation[i],
                        "work_before": before,
                        "work_after": list(work),
                    }
                )
                found = True
                break
        if not found:
            break

    return {
        "safe": all(finish),
        "sequence": seq,
        "remaining_work": work,
        "need": need,
        "blocked": [f"P{i + 1}" for i, done in enumerate(finish) if not done],
        "trace": trace,
    }


def disk_schedule(
    requests: list[int],
    head: int,
    algo: str = "SSTF",
) -> dict[str, Any]:
    """磁盘调度模拟（FCFS / SSTF）。"""
    algo = algo.upper()
    if algo not in ("FCFS", "SSTF"):
        raise ValueError(f"不支持的磁盘调度算法: {algo}")
    if not requests:
        raise ValueError("请求队列不能为空")

    order: list[int] = []
    distances: list[int] = []
    cur = head
    pending = list(requests)

    while pending:
        if algo == "FCFS":
            nxt = pending.pop(0)
        else:
            nxt = min(pending, key=lambda c: (abs(c - cur), c))
            pending.remove(nxt)
        dist = abs(nxt - cur)
        order.append(nxt)
        distances.append(dist)
        cur = nxt

    return {
        "algo": algo,
        "head": head,
        "order": order,
        "distances": distances,
        "total_seek": sum(distances),
        "avg_seek": round(sum(distances) / len(order), 2),
    }


def execute_tool(name: str, args: dict[str, Any], corpus_by_id: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """统一分发器，便于离线路由和线上 Function Calling 共用。"""
    if name == "simulate_page_replacement":
        return simulate_page_replacement(
            pages=args["pages"],
            frames=args["frames"],
            algo=args.get("algo", "LRU"),
            preload=args.get("preload"),
        )
    if name == "banker_safety":
        return banker_safety(
            available=args["available"],
            allocation=args["allocation"],
            max_need=args["max_need"],
        )
    if name == "disk_schedule":
        return disk_schedule(
            requests=args["requests"],
            head=args["head"],
            algo=args.get("algo", "SSTF"),
        )
    if name == "lookup_exam_lab":
        eid = args["exam_id"]
        doc = (corpus_by_id or {}).get(f"exam:{eid}")
        if not doc:
            return {"found": False, "exam_id": eid}
        return {
            "found": True,
            "exam_id": eid,
            "title": doc["title"],
            "lab_url": doc["lab_url"],
            "runnable": doc.get("run_params") is not None,
        }
    raise ValueError(f"未知工具: {name}")


def _parse_int_list(raw: str) -> list[int]:
    return [int(x) for x in re.findall(r"-?\d+", raw)]


def _parse_matrix(raw: str) -> list[list[int]]:
    return [_parse_int_list(line) for line in raw.strip().splitlines() if line.strip()]


def route_and_execute(query: str, hits: list[dict[str, Any]], corpus_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """根据用户意图和召回命中的真题参数，自动决定并调用确定性工具。"""
    q_lower = query.lower()
    calls: list[dict[str, Any]] = []

    top = hits[0] if hits else None
    run_params = top.get("run_params") if top else None
    lab_id = top.get("lab_id", "") if top else ""

    # 1) 页面置换：优先匹配命中真题的 page 参数，或直接解析查询中的序列 + 页框
    if top and lab_id == "page" and isinstance(run_params, list) and len(run_params) >= 3:
        pages = _parse_int_list(str(run_params[0]))
        frames = int(run_params[1])
        algo = str(run_params[2]).upper()
        if "fifo" in q_lower:
            algo = "FIFO"
        elif "opt" in q_lower:
            algo = "OPT"
        elif "lru" in q_lower:
            algo = "LRU"
        preload = _parse_int_list(str(run_params[4])) if len(run_params) >= 5 and str(run_params[4]) != "无" else []
        args = {"pages": pages, "frames": frames, "algo": algo, "preload": preload}
        if any(k in q_lower for k in ("lru", "fifo", "opt", "缺页", "置换", "怎么算", "推演", "模拟", "演示", " belady")):
            calls.append({"tool": "simulate_page_replacement", "args": args, "output": execute_tool("simulate_page_replacement", args)})
    elif any(k in q_lower for k in ("lru", "fifo", "opt")) and any(k in q_lower for k in ("缺页", "置换", "页框", "belady")):
        fm = re.search(r"(\d+)\s*个?\s*页框", q_lower)
        nums = _parse_int_list(q_lower)
        # 如果检测到经典 Belady 序列或显式序列
        if "belady" in q_lower and len(nums) < 4:
            seq = [1, 2, 3, 4, 1, 2, 5, 1, 2, 3, 4, 5]
            for f in (3, 4):
                args = {"pages": seq, "frames": f, "algo": "FIFO", "preload": []}
                calls.append({"tool": "simulate_page_replacement", "args": args, "output": execute_tool("simulate_page_replacement", args)})
        elif fm and len(nums) >= 4:
            frames = int(fm.group(1))
            seq = [n for n in nums if n != frames][:20] if nums[0] == frames else nums
            algo = "FIFO" if "fifo" in q_lower else ("OPT" if "opt" in q_lower else "LRU")
            if seq:
                args = {"pages": seq, "frames": frames, "algo": algo, "preload": []}
                calls.append({"tool": "simulate_page_replacement", "args": args, "output": execute_tool("simulate_page_replacement", args)})

    # 2) 银行家算法安全性检查
    if top and lab_id == "bank" and isinstance(run_params, list) and len(run_params) >= 3:
        args = {
            "available": _parse_int_list(str(run_params[0])),
            "allocation": _parse_matrix(str(run_params[1])),
            "max_need": _parse_matrix(str(run_params[2])),
        }
        calls.append({"tool": "banker_safety", "args": args, "output": execute_tool("banker_safety", args)})

    # 3) 磁盘调度（从真题或自由文本）
    if top and lab_id == "disk" and isinstance(run_params, list) and len(run_params) >= 3:
        algo = "FCFS" if "fcfs" in q_lower else "SSTF"
        args = {
            "requests": _parse_int_list(str(run_params[0])),
            "head": int(run_params[1]),
            "algo": algo,
        }
        calls.append({"tool": "disk_schedule", "args": args, "output": execute_tool("disk_schedule", args)})
    elif ("sstf" in q_lower or "fcfs" in q_lower) and any(k in q_lower for k in ("磁道", "磁盘", "寻道", "柱面")):
        hm = re.search(r"(\d+)\s*号?\s*(?:磁道|柱面)", q_lower)
        nums = _parse_int_list(q_lower)
        if hm and len(nums) >= 3:
            head = int(hm.group(1))
            reqs = [n for n in nums if n != head]
            algo = "FCFS" if "fcfs" in q_lower else "SSTF"
            if reqs:
                args = {"requests": reqs, "head": head, "algo": algo}
                calls.append({"tool": "disk_schedule", "args": args, "output": execute_tool("disk_schedule", args)})

    # 4) 如果命中真题，附带实验深链接查询
    if top and top.get("kind") == "exam":
        eid = top["id"].split(":", 1)[1]
        calls.append(
            {
                "tool": "lookup_exam_lab",
                "args": {"exam_id": eid},
                "output": execute_tool("lookup_exam_lab", {"exam_id": eid}, corpus_by_id),
            }
        )

    return calls
