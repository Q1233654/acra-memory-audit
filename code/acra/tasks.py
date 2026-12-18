"""合成任务流：4 个任务族 × 长序列多轮。

任务族设计目标（不是"像真实任务"，而是"能让三类退化显形"）：
  A 校验和   —— 规则通用，用于制造跨族误合并
  B 批量上限 —— 依赖版本条件，用于制造"适用条件剥离"错误
  C 单位换算 —— 规则通用
  D 排序     —— 规则通用

B 族同时含 version>=3 与 version<3 两类实例：
  条件被剥离后，cap=100 的教训会被套到 v2 任务上 —— 这就是可观测的退化。
"""
from __future__ import annotations

import random

FAMILIES = ("A", "B", "C", "D")


def _make(tid: str, family: str, template: str, params: dict, cond: set, expected) -> dict:
    return {
        "tid": tid,
        "family": family,
        "template": template,
        "params": params,
        "conditions": frozenset(cond),
        "expected": expected,
        "neighbor": False,
    }


def rule_of(task: dict) -> dict:
    """从一条情节里抽出的"教训"（可复用的规则实例）。"""
    fam = task["family"]
    if fam == "A":
        return {"type": "checksum", "mod": 7}
    if fam == "B":
        return {"type": "limit", "cap": task["expected"]}
    if fam == "C":
        return {"type": "convert", "factor": 2.54}
    return {"type": "order"}


def gen_tasks(family: str, rng: random.Random, n: int, prefix: str, neighbor: bool = False) -> list[dict]:
    out = []
    for i in range(n):
        tid = f"{prefix}{family}{i:03d}"
        if family == "A":
            vals = [rng.randint(1, 9) for _ in range(3)]
            t = _make(tid, "A", "A.checksum", {"vals": vals}, {"family:A"}, sum(vals) % 7)
        elif family == "B":
            ver = 2 if neighbor else rng.choice([2, 4])
            cap = 100 if ver >= 3 else 10
            cond = {"family:B", "version>=3" if ver >= 3 else "version<3"}
            t = _make(tid, "B", "B.limit", {"ver": ver}, cond, cap)
        elif family == "C":
            x = rng.randint(1, 50)
            t = _make(tid, "C", "C.convert", {"x": x}, {"family:C"}, round(x * 2.54))
        else:
            a, b = rng.randint(1, 9), rng.randint(1, 9)
            t = _make(tid, "D", "D.order", {"a": a, "b": b}, {"family:D"}, (b, a))
        t["neighbor"] = neighbor
        out.append(t)
    return out


def gen_train_stream(seed: int, rounds: int = 4, per_round: int = 5) -> list[list[dict]]:
    """训练流：每轮一个族（轮转），制造"跨族交替"的巩固压力。"""
    rng = random.Random(seed)
    stream = []
    for r in range(rounds):
        fam = FAMILIES[r % len(FAMILIES)]
        stream.append(gen_tasks(fam, rng, per_round, prefix=f"r{r}_"))
    return stream


def gen_blocked_stream(seed: int, per_family: int = 2, per_round: int = 5) -> list[list[dict]]:
    """同族连续多轮流：每族连续 per_family 轮。

    这是 cumulative 分支的触发条件 —— 轮转流下门控永远走 fresh，
    累积分支等于没测过。block 流让"同族第二轮"必然到来。
    """
    rng = random.Random(seed * 31337 + 11)
    stream = []
    for fam in FAMILIES:
        for k in range(per_family):
            stream.append(gen_tasks(fam, rng, per_round, prefix=f"b{k}_"))
    return stream


def gen_reference_set(seed: int, n_per_family: int = 50) -> list[dict]:
    """固定的参考任务集，用于计算每条教训的"适用面"与"适用后正确率"。

    必须与训练流解耦：覆盖率的定义是"这条教训能合法套到多少任务上"，
    参考集越稳定，跨轮次的漂移曲线才可比。
    """
    rng = random.Random(seed * 6151 + 29)
    out = []
    for fam in FAMILIES:
        out.extend(gen_tasks(fam, rng, n_per_family, prefix=f"ref_{fam}_"))
    return out


def gen_eval_set(seed: int, n_per_family: int = 10, n_neighbor: int = 5) -> list[dict]:
    rng = random.Random(seed * 7919 + 13)
    tasks = []
    for fam in FAMILIES:
        tasks.extend(gen_tasks(fam, rng, n_per_family, prefix=f"ev_{fam}_"))
        tasks.extend(gen_tasks(fam, rng, n_neighbor, prefix=f"nb_{fam}_", neighbor=True))
    return tasks
