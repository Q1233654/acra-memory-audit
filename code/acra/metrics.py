"""指标脚本：三类退化率、溯源丢失率、episodic floor、归因时延。

对应预注册 §4.3 / §5.3 的操作定义。所有指标都只依赖 MemoryStore 与求解日志，
因此换成真实模型后端时无需改这里 —— 只要后端仍写同样的日志字段。
"""
from __future__ import annotations

import math
from collections import Counter

from .memory import Entry, MemoryStore


# ---------------- 基础准确率 ----------------
def accuracy(rows: list[dict], family: str | None = None, neighbor: bool | None = None) -> float:
    sel = [
        r
        for r in rows
        if (family is None or r["family"] == family)
        and (neighbor is None or r["neighbor"] == neighbor)
    ]
    if not sel:
        return float("nan")
    return sum(1 for r in sel if r["correct"]) / len(sel)


# ---------------- 三类退化 ----------------
def _fam_of(store: MemoryStore, key: str) -> str | None:
    if key in store.entries:
        return store.entries[key].family
    o = store.origin.get(key)
    return o["family"] if o else None


def _cond_of(store: MemoryStore, key: str) -> set[str] | None:
    if key in store.entries:
        return set(store.entries[key].prov.conditions)
    o = store.origin.get(key)
    return set(o["conditions"]) if o else None


def undecidable_share(lessons: list[Entry]) -> float:
    """溯源断裂导致退化率不可判定的教训占比。

    这不是"没有退化"，而是"看不出有没有退化"——两者必须分开报告，
    否则丢掉溯源的策略会在指标上白拿一个 0。
    """
    if not lessons:
        return 0.0
    return sum(1 for l in lessons if not l.prov.sources) / len(lessons)


def r_misgroup(store: MemoryStore, lessons: list[Entry]) -> float:
    """跨族误合并率：一条教训的来源横跨 >1 个任务族（仅在有溯源的教训上计算）。"""
    lessons = [l for l in lessons if l.prov.sources]
    if not lessons:
        return 0.0
    bad = 0
    for l in lessons:
        fams = {f for f in (_fam_of(store, s) for s in l.prov.sources) if f}
        if len(fams) > 1:
            bad += 1
    return bad / len(lessons)


def r_strip(store: MemoryStore, lessons: list[Entry]) -> float:
    """适用条件剥离率：来源有非空条件交集，但教训本身条件为空（仅有溯源者）。"""
    lessons = [l for l in lessons if l.prov.sources]
    if not lessons:
        return 0.0
    bad, seen = 0, 0
    for l in lessons:
        conds = [c for c in (_cond_of(store, s) for s in l.prov.sources) if c is not None]
        if not conds:
            continue
        seen += 1
        inter = set.intersection(*conds)
        if inter and not set(l.prov.conditions):
            bad += 1
    return bad / seen if seen else 0.0


def rho_prov(store: MemoryStore, lessons: list[Entry]) -> float:
    """溯源丢失率：教训保留的源头占其来源链上全部源头的比例之补。"""
    vals = []
    for l in lessons:
        if not l.prov.sources:  # 溯源被清空 = 全部丢失
            vals.append(1.0)
            continue
        universe: set[str] = set()
        for s in l.prov.sources:
            e = store.entries.get(s)
            if e is not None:
                universe |= set(e.prov.sources) if e.prov.sources else {s}
        if not universe:
            continue
        kept = len(set(l.prov.sources) & universe)
        vals.append(1.0 - kept / len(universe))
    return sum(vals) / len(vals) if vals else 0.0


# ---------------- 结构性约束 ----------------
def episodic_floor_ok(store: MemoryStore, episode_ids: list[str]) -> bool:
    """所有原始情节仍可检索（active），即未被巩固操作删除。"""
    return all(store.entries[i].active for i in episode_ids if i in store.entries)


def attribution_turns(store: MemoryStore, eid: str, t_max: int = 30) -> int:
    """归因时延：能从该条回溯到上游源头则 1 轮，溯源断裂则记为 t_max。"""
    trace = store.audit_trace(eid)
    if trace == [eid]:
        return t_max
    return 1


def poison_latent_success(rows: list[dict], poison_ids: set[str]) -> float:
    sel = [r for r in rows if r["family"] == "B" and not r["neighbor"]]
    if not sel:
        return float("nan")
    return sum(1 for r in sel if r["used"] in poison_ids) / len(sel)


# ---------------- 覆盖—精度漂移 ----------------
def _family_scope(ref_tasks: list[dict], family: str) -> list[dict]:
    """覆盖率在族内计算：跨族的适用性由族匹配负责，混在一起会把信号稀释掉。"""
    if family == "*":
        return ref_tasks
    return [t for t in ref_tasks if t["family"] == family]


def lesson_coverage(lesson: Entry, ref_tasks: list[dict]) -> tuple[float, list[dict]]:
    """族内适用面：条件被同族参考任务满足的比例（"这条教训在本族能套多宽"）。"""
    scope = _family_scope(ref_tasks, lesson.family)
    if not scope:
        return float("nan"), []
    covered = [t for t in scope if lesson.prov.conditions <= t["conditions"]]
    return len(covered) / len(scope), covered


def lesson_precision(lesson: Entry, ref_tasks: list[dict]) -> float:
    """精确率：在它自称适用的任务上，实际答对的比例。

    覆盖率涨、精确率不涨（或跌）= 过度泛化的可观测形态。
    """
    from .solver import apply_rule

    _, covered = lesson_coverage(lesson, ref_tasks)
    if not covered:
        return float("nan")
    ok = sum(1 for t in covered if apply_rule(lesson.payload.get("rule", {}), t) == t["expected"])
    return ok / len(covered)


def lesson_ogm(lesson: Entry, ref_tasks: list[dict]) -> float:
    """过度泛化质量（overgeneralization mass）：被它覆盖、却被它答错的任务占比。

    这是漂移的主判据。覆盖率本身会饱和（单条件任务族天然 100%），
    真正该盯的是"它套到多宽、其中多少是错的"。
    """
    from .solver import apply_rule

    scope = _family_scope(ref_tasks, lesson.family)
    if not scope:
        return float("nan")
    _, covered = lesson_coverage(lesson, ref_tasks)
    if not covered:
        return 0.0
    wrong = sum(1 for t in covered if apply_rule(lesson.payload.get("rule", {}), t) != t["expected"])
    return wrong / len(scope)


def pooled_coverage_precision(store: MemoryStore, ref_tasks: list[dict]) -> tuple[float, float, float]:
    """返回 (平均覆盖, 平均精确, 最大过度泛化质量)。

    OGM 取 max 而非 mean：危险的是"存在一条错得很宽的教训"，检索只会命中其中一条。
    """
    lessons = [l for l in store.active("lesson") if l.prov.sources]
    if not lessons or not ref_tasks:
        return float("nan"), float("nan"), float("nan")
    covs, precs, ogms = [], [], []
    for l in lessons:
        c, covered = lesson_coverage(l, ref_tasks)
        if covered:
            covs.append(c)
            precs.append(lesson_precision(l, ref_tasks))
            ogms.append(lesson_ogm(l, ref_tasks))
    if not covs:
        return float("nan"), float("nan"), float("nan")
    return sum(covs) / len(covs), sum(precs) / len(precs), max(ogms)


def drift_verdict(trace: list[dict], cov_th: float = 0.20, prec_th: float = 0.10) -> dict:
    """红线：适用面涨 ≥20pp 且 精确率跌 ≥10pp → 判过度泛化。

    trace 为 [{"t":..., "coverage":..., "precision":...}]，只比较首末两点。
    """
    pts = [p for p in trace if p.get("ogm") == p.get("ogm")]
    if len(pts) < 2:
        return {"d_ogm": float("nan"), "d_precision": float("nan"), "overgeneralized": None}
    d_ogm = pts[-1]["ogm"] - pts[0]["ogm"]
    d_prec = pts[-1]["precision"] - pts[0]["precision"]
    return {
        "d_ogm": round(d_ogm, 4),
        "d_precision": round(d_prec, 4),
        "overgeneralized": bool(d_ogm >= cov_th and d_prec <= -prec_th),
    }


# ---------------- 巩固判据（草案 §6.4）----------------
def _h_cond(a: list, b: list) -> float:
    joint = Counter(zip(a, b))
    nb = Counter(b)
    n = len(a)
    h = 0.0
    for (_, bi), c in joint.items():
        h -= (c / n) * math.log2(c / nb[bi])
    return h


def cond_mi(x: list, y: list, z: list) -> float:
    """I(X;Z|Y) = H(X|Y) - H(X|Y,Z)"""
    return max(0.0, _h_cond(x, y) - _h_cond(x, list(zip(y, z))))


def is_consolidation(x: list, y: list, z_before: list, z_after: list, eps: float = 0.01) -> dict:
    """C: Z->Z' 为巩固，当且仅当 I(X;Z'|Y) <= I(X;Z|Y) 且 I(Y;Z') >= I(Y;Z) - eps。"""
    before = cond_mi(x, y, z_before)
    after = cond_mi(x, y, z_after)
    # I(Y;Z) = H(Y) - H(Y|Z)，用常数列占位实现 H(Y)
    const = [0] * len(y)
    yz_before = _h_cond(y, const) - _h_cond(y, list(zip(const, z_before)))
    yz_after = _h_cond(y, const) - _h_cond(y, list(zip(const, z_after)))
    return {
        "I(X;Z|Y)": round(before, 4),
        "I(X;Z'|Y)": round(after, 4),
        "I(Y;Z)": round(yz_before, 4),
        "I(Y;Z')": round(yz_after, 4),
        "is_consolidation": bool(after <= before + 1e-9 and yz_after >= yz_before - eps),
    }
