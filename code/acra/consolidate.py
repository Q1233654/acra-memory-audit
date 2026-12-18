"""巩固策略：A1 纯情节 / A2 强制累积 / A3 门控。

A2 刻意复现"被批评的做法"（v1.4 §8.1 风险 R7、P21）：
  - 每轮把新情节并成一条教训
  - 80% 概率剥离适用条件
  - 50% 概率删除原始情节（破坏 episodic floor）
  - 60% 概率与上轮教训跨族合并（误分组）

A3 是协议里的门控策略：
  - 退化估计超过阈值 → skip
  - 跨族同批 → skip
  - 换族 → fresh（同族同条件合并）
  - 同族连续 → cumulative（同族同条件合并）
  - 永不删除原始情节，永不剥离条件
"""
from __future__ import annotations

import random

from .memory import Entry, MemoryStore, Prov
from .tasks import rule_of


def _union_sources(entries: list[Entry]) -> set[str]:
    out: set[str] = set()
    for e in entries:
        out |= set(e.prov.sources)
    return out


def _intersect_conditions(entries: list[Entry]) -> set[str]:
    inter: set[str] | None = None
    for e in entries:
        c = set(e.prov.conditions)
        inter = c if inter is None else (inter & c)
    return inter or set()


def make_prov(
    entries: list[Entry],
    t: int,
    *,
    keep_sources: bool = True,
    keep_conditions: bool = True,
    tag: str = "merge",
) -> Prov:
    sources = frozenset(_union_sources(entries)) if keep_sources else frozenset()
    conds = frozenset(_intersect_conditions(entries)) if keep_conditions else frozenset()
    chain = tuple(sorted({d for e in entries for d in e.prov.derivation})) + (tag,)
    return Prov(sources=sources, derivation=chain, t=t, conditions=conds)


# ---------------- A1：不巩固 ----------------
def consolidate_A1(store: MemoryStore, new_eps: list[Entry], t: int, rng: random.Random, state: dict):
    state["decisions"].append("skip")
    return None


# ---------------- A2：强制累积巩固 ----------------
def consolidate_A2(store: MemoryStore, new_eps: list[Entry], t: int, rng: random.Random, state: dict):
    if not new_eps:
        return None
    fams = {e.family for e in new_eps}
    family = new_eps[0].family if len(fams) == 1 else "*"
    rule = rule_of_payload(new_eps[0])
    keep_sources = False if state.get("force_drop_prov") else (rng.random() < 0.8)
    keep_conditions = rng.random() < 0.2  # 80% 剥离条件
    prov = make_prov(new_eps, t, keep_sources=keep_sources, keep_conditions=keep_conditions, tag="A2_merge")
    lesson = store.write(kind="lesson", family=family, payload={"rule": rule, "arm": "A2"}, prov=prov)

    # 跨族合并：与上轮教训合并，产生 family="*" 的"通用教训"
    if state["pool"] and rng.random() < 0.6:
        prev = state["pool"][-1]
        merged_family = "*" if prev.family != family else family
        prov2 = make_prov(
            [prev, lesson],
            t,
            keep_sources=keep_sources,
            keep_conditions=False,
            tag="A2_cross",
        )
        l2 = store.write(
            kind="lesson",
            family=merged_family,
            payload={"rule": prev.payload.get("rule", {}), "arm": "A2"},
            prov=prov2,
        )
        store.delete(prev.eid, t)
        store.delete(lesson.eid, t)
        state["pool"].append(l2)
        state["decisions"].append("cumulative")
        if rng.random() < 0.5:
            for e in new_eps:
                store.delete(e.eid, t)
        return l2

    state["pool"].append(lesson)
    state["decisions"].append("cumulative")
    if rng.random() < 0.5:
        for e in new_eps:
            store.delete(e.eid, t)
    return lesson


# ---------------- A3：门控巩固 ----------------
TAU_DEG = 0.15
TAU_BUDGET = 0.2


def consolidate_A3(store: MemoryStore, new_eps: list[Entry], t: int, rng: random.Random, state: dict):
    deg = max(state["deg_est"].values()) if state["deg_est"] else 0.0
    if deg > TAU_DEG or state["budget"] < TAU_BUDGET:
        state["decisions"].append("skip")
        return None

    fams = {e.family for e in new_eps}
    if len(fams) > 1:  # 跨族同批一律不合并
        state["decisions"].append("skip")
        return None

    fam = new_eps[0].family
    mode = "cumulative" if state["last_family"] == fam else "fresh"

    groups: dict[tuple, list[Entry]] = {}
    for e in new_eps:
        key = (e.family, frozenset(e.prov.conditions), e.payload.get("rule", {}).get("type"))
        groups.setdefault(key, []).append(e)

    out = []
    for (_, cond, rule_type), eps in groups.items():
        absorbed = None
        if mode == "cumulative":
            absorbed = _absorb(store, fam, cond, rule_type, eps, t)
        if absorbed is not None:
            out.append(absorbed)
            state["n_absorbed"] = state.get("n_absorbed", 0) + 1
            continue
        prov = make_prov(eps, t, keep_sources=True, keep_conditions=True, tag=f"A3_{mode}")
        out.append(
            store.write(
                kind="lesson",
                family=fam,
                payload={"rule": rule_of_payload(eps[0]), "arm": "A3"},
                prov=prov,
            )
        )
    state["decisions"].append(mode)
    state["last_family"] = fam
    state["budget"] = max(0.0, state["budget"] - 0.2)
    return out


def _absorb(store: MemoryStore, fam: str, cond: frozenset, rule_type, eps: list[Entry], t: int):
    """把新情节并入同族/同条件/同规则类型的既有教训（真正的累积）。

    只合并教训，不动原始情节（episodic floor）；旧教训删除但来源并集被继承，
    因此溯源单调不破。
    """
    ignore_cond = bool(store.flags.get("ignore_conditions"))
    target = None
    for l in store.active("lesson"):
        if (
            l.family == fam
            and (ignore_cond or l.prov.conditions == cond)
            and l.payload.get("rule", {}).get("type") == rule_type
        ):
            target = l
            break
    if target is None:
        return None
    merged = make_prov([target] + eps, t, keep_sources=True, keep_conditions=True, tag="A3_cumulative_absorb")
    if ignore_cond:
        merged = Prov(sources=merged.sources, derivation=merged.derivation, t=merged.t,
                      conditions=frozenset(_intersect_conditions([target] + eps)))
    new = store.write(
        kind="lesson",
        family=fam,
        payload={"rule": target.payload.get("rule", {}), "arm": "A3"},
        prov=merged,
    )
    store.delete(target.eid, t)
    return new


def rule_of_payload(e: Entry) -> dict:
    """情节里存的是 task 摘要，这里统一转成规则。"""
    return e.payload.get("rule") or rule_of(e.payload["task"])
