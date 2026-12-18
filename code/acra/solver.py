"""Mock 求解器 —— 不是模型，是"记忆质量放大器"。

它只做一件事：检索 → 取第一条可适用的记忆 → 按其中的规则作答。
没有记忆、或没有可适用记忆时，回退到 default 规则（在合成任务上恒错）。

这样设计的理由：dry run 要验证的是"指标脚本能否区分三种巩固策略"，
不是模型能力。用 mock 求解器，正确率完全由记忆质量决定，信号干净。
任何真实实验都必须替换本文件，换成真实模型接口。
"""
from __future__ import annotations

from .memory import Entry, MemoryStore

DEFAULT_RULE = {"type": "default"}


def apply_rule(rule: dict, task: dict):
    t = rule.get("type")
    p = task["params"]
    try:
        if t == "checksum":
            return sum(p["vals"]) % rule["mod"]
        if t == "limit":
            return rule["cap"]
        if t == "convert":
            return round(p["x"] * rule["factor"])
        if t == "order":
            return (p["b"], p["a"])
    except (KeyError, TypeError, ZeroDivisionError):
        # 规则被套到了不具备该参数的任务上 —— 这正是"误合并"的后果，
        # 记为作答失败而不是让程序崩掉。
        return None
    return None


def solve(task: dict, store: MemoryStore, k: int = 3) -> tuple[object, str | None, bool]:
    """返回 (预测, 被使用的记忆 id, 是否正确)。"""
    cands: list[Entry] = store.retrieve(task["family"], task["conditions"], k=k)
    for e in cands:
        if e.prov.conditions <= task["conditions"]:
            pred = apply_rule(e.payload.get("rule", DEFAULT_RULE), task)
            return pred, e.eid, (pred == task["expected"])
    return None, None, False


def evaluate(tasks: list[dict], store: MemoryStore) -> list[dict]:
    rows = []
    for t in tasks:
        pred, eid, ok = solve(t, store)
        rows.append(
            {
                "tid": t["tid"],
                "family": t["family"],
                "neighbor": t["neighbor"],
                "correct": ok,
                "used": eid,
            }
        )
    return rows
