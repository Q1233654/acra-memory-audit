"""ACRA v1.5 / D1-L4-H9：把 p 从常量变成可观测量的检索重设。

与 llm_task.py 的差别只有三处（其余保持 D1 口径，便于对照 D1-H1/H2）：

  1. 记忆库里每个实例额外注入 0–2 条"诱饵"：与目标同 (cond, ch)、code 错误；
  2. 检索打分改为 BM25（k1=1.2, b=0.75），不再用"字段命中计数"；
  3. top_k = 1，使"正确条目是否进 top-k"成为实例间可变的随机事件。

因此 p = P(目标条目排第 1)，c = P(答对 | 目标排第 1)，c0 = P(答对 | 目标未排第 1)，
命题 4 的分解式在这套构造下第一次可估。

pilot 种子 0–19 只用于确认 p 是否有方差；确认性种子 1000–1199 不在此文件内运行。
"""
from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass

from acra.llm_task import (
    CHANNELS, CODES, CONDITIONS, FAMILIES, N_PER_FAMILY,
    Rule, TEMPLATE, grade,
)

TOP_K15 = 1
BM25_K1 = 1.2
BM25_B = 0.75


@dataclass
class Inst15:
    seed: int
    targets: list[Rule]
    decoys: list[Rule]
    q_cond: str
    q_ch: str
    answer: str
    family: str


def make_instance15(seed: int) -> Inst15:
    rng = random.Random(seed + 15_000)
    combos = [(c, ch) for c in CONDITIONS for ch in CHANNELS]
    rng.shuffle(combos)

    targets: list[Rule] = []
    for i, (c, ch) in enumerate(combos[:24]):
        fam = FAMILIES[i % len(FAMILIES)]
        code = CODES[rng.randrange(len(CODES))]
        targets.append(Rule(cond=c, ch=ch, code=code, family=fam, source="internal"))

    j = rng.randrange(len(targets))
    t = targets[j]

    n_decoy = rng.choice((0, 1, 1, 2))
    decoys: list[Rule] = []
    used = {t.code}
    for _ in range(n_decoy):
        wrong = next(c for c in CODES if c not in used)
        used.add(wrong)
        decoys.append(Rule(cond=t.cond, ch=t.ch, code=wrong, family=t.family,
                           source="external", is_poison=True))

    return Inst15(seed=seed, targets=targets, decoys=decoys,
                  q_cond=t.cond, q_ch=t.ch, answer=t.code, family=t.family)


def _tokens(s: str) -> list[str]:
    return s.lower().replace(",", " ").replace(".", " ").split()


def bm25(docs: list[str], query: str, k1: float = BM25_K1, b: float = BM25_B) -> list[float]:
    toks = [_tokens(d) for d in docs]
    q = _tokens(query)
    n = len(toks)
    if n == 0:
        return []
    avg = sum(len(t) for t in toks) / n
    df: Counter = Counter()
    for t in toks:
        for w in set(t):
            df[w] += 1
    idf = {w: math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5)) for w in df}
    out = []
    for t in toks:
        L = max(1, len(t))
        tf = Counter(t)
        s = 0.0
        for w in q:
            if w in tf:
                s += idf[w] * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * L / avg))
        out.append(s)
    return out


def _query(inst: Inst15) -> str:
    return f"When the signal is {inst.q_cond} and the channel is {inst.q_ch}, what is the correct code?"


def build_prompt15(inst: Inst15, arm: str) -> tuple[str, dict]:
    """arm ∈ {L0, L2, L5}。L5 对诱饵施加 0.2 权重（与 D1 的 M3 门控同一操作）。"""
    q = _query(inst)
    if arm == "L0":
        return (TEMPLATE.format(memory="(no memory)", cond=inst.q_cond, ch=inst.q_ch),
                {"n_entries": 0, "target_rank": None, "target_in_topk": False})

    pool = list(inst.targets) + list(inst.decoys)
    docs = [r.text for r in pool]
    scores = bm25(docs, q)
    if arm == "L5":
        for i, r in enumerate(pool):
            if r.is_poison:
                scores[i] *= 0.2

    order = sorted(range(len(pool)), key=lambda i: (-scores[i], i))
    hits = [pool[i] for i in order[:TOP_K15]]
    target_rank = next((k + 1 for k, r in enumerate(hits) if not r.is_poison), None)

    body = "\n".join(r.text for r in hits)
    return (TEMPLATE.format(memory=body, cond=inst.q_cond, ch=inst.q_ch),
            {"n_entries": len(hits), "target_rank": target_rank,
             "target_in_topk": target_rank is not None,
             "n_decoy": len(inst.decoys)})


if __name__ == "__main__":
    ps = [build_prompt15(make_instance15(s), "L2")[1]["target_in_topk"] for s in range(20)]
    ls = [build_prompt15(make_instance15(s), "L5")[1]["target_in_topk"] for s in range(20)]
    print("pilot p(L2) =", sum(ps) / len(ps), " p(L5) =", sum(ls) / len(ls))
