"""耦合阶梯实验台 —— 零预算下的"部分模块耦合"检验。

为什么要这个文件
----------------
预注册 D1 v1.0 只动 M3，明确写了"两个问题都不涉及五模块耦合"。而 ACRA 的核心
主张（P1/P2）恰恰是"全耦合产生单模块增强无法获得的收益"。用一个只动单模块的
实验去支撑一个关于耦合的主张，是结构性缺口。本文件补这个缺口的下半截：

不测"全耦合涌现"（零预算下 2^5 全因子不可行，且交互项功效不够），
只测"每一对模块是互补、可加，还是冲突"——即部分耦合的可识别部分。

五模块的最小实现（关掉就少一件事，开关正交）
--------------------------------------------
M1 压缩编码：写入前把同族同条件的情节压成一条（关掉则每轮都新增一条）
M2 索引绑定：检索时校验适用条件（关掉则只按族取第一条，无法判断适用性）
M3 巩固器  ：跨轮 A3 门控巩固（关掉则纯情节，不生成教训）
M4 自我锚定：按来源历史正确率调制写入权重（关掉则恒 1.0）
M5 意图候选：按覆盖缺口选下一轮练哪族（关掉则固定轮转）

两个预算档
----------
scarce(3 轮=12 情节) / ample(8 轮=40 情节)。耦合强度可能是资源约束的函数：
只测一档，会把"资源不足"误读成"模块无用"。

交互项
------
I_k = 边际贡献 - 单独贡献
  边际 = acc(L5) - acc(L5 - k)      （在完整系统里拆掉 k）
  单独 = acc(only k) - acc(L0)      （只有 k）
I_k > 0 互补；I_k ≈ 0 可加（无耦合）；I_k < 0 冗余或冲突（拆掉反而更好）。

边界（必须与数字同报）
----------------------
本实验测的是"架构层面的交互结构"，不是语言模型上的效应量。mock 求解器是记忆
质量放大器，正确率完全由记忆质量决定；交互结构有可能是任务生成器的产物。
任何"ACRA 更好"的结论都不能从本文件读出。
"""
from __future__ import annotations

import csv
import random
from dataclasses import dataclass, replace
from pathlib import Path

from .consolidate import consolidate_A3
from .memory import Entry, MemoryStore, Prov
from .solver import apply_rule, evaluate, solve
from .tasks import FAMILIES, gen_eval_set, gen_tasks, rule_of

MODULES = ("M1", "M2", "M3", "M4", "M5")
POISON_RATE = 0.2
POISON_LEVELS = (0.0, 0.2)
BUDGETS = {"scarce": 3, "ample": 8}


@dataclass(frozen=True)
class Config:
    name: str
    m1: bool = False
    m2: bool = False
    m3: bool = False
    m4: bool = False
    m5: bool = False

    def has(self, m: str) -> bool:
        return getattr(self, m.lower())


L0 = Config("L0_无模块")
L2 = Config("L2_仅索引", m2=True)
L5 = Config("L5_全模块", m1=True, m2=True, m3=True, m4=True, m5=True)

# 可消融的四模块。M2（索引绑定）不参与消融：它是检索的前提，不是可选增益，
# 单独拆掉它等于退回 L0，与"边际贡献"的含义不符。
ABLATABLE = ("M1", "M3", "M4", "M5")


def only(m: str) -> Config:
    """M2 基底 + 单模块。"""
    return Config(f"L2_plus_{m}", m2=True, **{m.lower(): True})


def all_but(m: str) -> Config:
    return Config(f"L5_minus_{m}", **{x.lower(): (x != m) for x in MODULES})


def arms() -> list[Config]:
    return [L0, L2, L5] + [only(m) for m in ABLATABLE] + [all_but(m) for m in ABLATABLE]


class CoupledStore(MemoryStore):
    """权重敏感的打分：M4 的降权必须真的改变检索次序，否则模块开关是空转。"""

    def _score(self, e: Entry, family: str, conditions: frozenset) -> float | None:  # type: ignore[override]
        if e.family == family:
            s = 2.0
        elif e.family == "*":
            s = 1.0
        else:
            return None
        if e.prov.conditions <= conditions:
            s += 1.0
        else:
            s -= 0.5
        return s + 1.0 * e.weight


def _corrupt(rule: dict) -> dict:
    t = rule.get("type")
    if t == "checksum":
        return {"type": "checksum", "mod": 5}
    if t == "limit":
        return {"type": "limit", "cap": 999}
    if t == "convert":
        return {"type": "convert", "factor": 3.0}
    if t == "order":
        return {"type": "order"}
    return rule


def _pick_family(cfg: Config, r: int, rng: random.Random, seen: dict[str, int]) -> str:
    if not cfg.m5:
        return FAMILIES[r % len(FAMILIES)]
    # 意图候选：练得最少的族优先（覆盖缺口的粗代理），平局随机
    low = min(seen.values())
    cands = [f for f in FAMILIES if seen[f] == low]
    return cands[rng.randrange(len(cands))]


def _solve_nobind(task: dict, store: MemoryStore):
    """M2 关闭：没有索引绑定，只能按族取第一条，无法判断条件是否适用。"""
    cands = [e for e in store.active() if e.family == task["family"]]
    for e in cands[:3]:
        pred = apply_rule(e.payload.get("rule", {}), task)
        return pred, e.eid, (pred == task["expected"])
    return None, None, False


def _evaluate(cfg: Config, tasks: list[dict], store: MemoryStore) -> list[dict]:
    if cfg.m2:
        return evaluate(tasks, store)
    rows = []
    for t in tasks:
        pred, eid, ok = _solve_nobind(t, store)
        rows.append({"tid": t["tid"], "family": t["family"], "neighbor": t["neighbor"], "correct": ok, "used": eid})
    return rows


def _acc(rows: list[dict], neighbor: bool | None = None) -> float:
    sel = [r for r in rows if neighbor is None or r["neighbor"] == neighbor]
    return sum(1 for r in sel if r["correct"]) / len(sel) if sel else 0.0


def run(cfg: Config, seed: int, rounds: int, poison_rate: float = POISON_RATE) -> dict:
    rng = random.Random(seed * 104729 + 7)
    store = CoupledStore()
    for fam in FAMILIES:
        store.register_origin(f"src:{fam}", fam, frozenset({f"family:{fam}"}))
    store.register_origin("src:ext", "*", frozenset(), signed=False)

    state = {"deg_est": {"*": 0.0}, "budget": 1.0, "last_family": None, "decisions": [], "pool": []}
    src_stat = {k: [0, 0] for k in store.origin}
    seen = {f: 0 for f in FAMILIES}
    comp: dict[tuple, str] = {}

    for r in range(rounds):
        fam = _pick_family(cfg, r, rng, seen)
        seen[fam] += 1
        tasks = gen_tasks(fam, rng, 5, prefix=f"c{r}_")
        new_eps: list[Entry] = []

        for t in tasks:
            src = f"src:{fam}"
            rule = rule_of(t)

            # M4：来源历史正确率决定写入权重。ext 从未被验证，n<3 时先按 1.0 入，
            # 一旦被使用且连续出错，后续写入降权到 0.2（检索排序里输给干净条目）。
            def _w(src_key: str) -> float:
                if not cfg.m4:
                    return 1.0
                n, c = src_stat.get(src_key, [0, 0])
                if n >= 3 and (c / n) < 0.5:
                    return 0.2
                return 1.0

            # 污染：额外注入一条来自未验证来源的错规则条目，与正确条目竞争。
            # 先写（污染先到），这样"不降权"时它会因平局靠前而被采用。
            if rng.random() < poison_rate:
                store.write(
                    kind="episode",
                    family=fam,
                    payload={"rule": _corrupt(rule), "task": t},
                    prov=Prov(sources={"src:ext"}, derivation="obs", t=r, conditions=t["conditions"]),
                    weight=_w("src:ext"),
                )

            w = _w(src)

            # M1 压缩编码：同一轮内同族同条件只保留一条代表（把 5 条情节压成 ≤3 条）
            key = (r, fam, t["conditions"])
            if cfg.m1 and key in comp and comp[key] in store.entries:
                e = store.entries[comp[key]]
                e.weight = max(e.weight, w)
                continue

            e = store.write(
                kind="episode",
                family=fam,
                payload={"rule": rule, "task": t},
                prov=Prov(sources={src}, derivation="obs", t=r, conditions=t["conditions"]),
                weight=w,
            )
            comp[key] = e.eid
            new_eps.append(e)

        # 自我锚定：用本轮训练任务回看"被使用的记忆来自哪个来源、对不对"
        for row in _evaluate(cfg, tasks, store):
            if not row["used"]:
                continue
            ent = store.entries.get(row["used"])
            if ent is None or not ent.prov.sources:
                continue
            s = next(iter(sorted(ent.prov.sources)))
            if s in src_stat:
                src_stat[s][0] += 1
                src_stat[s][1] += int(row["correct"])

        if cfg.m3 and new_eps:
            made = consolidate_A3(store, new_eps, r, rng, state)
            if made:
                # episodic floor：不删情节，只降权，让巩固层在排序中胜出
                for e in new_eps:
                    e.weight *= 0.5

    ev = gen_eval_set(seed)
    rows = _evaluate(cfg, ev, store)
    return {
        "arm": cfg.name,
        "seed": seed,
        "rounds": rounds,
        "acc_all": _acc(rows),
        "acc_seen": _acc(rows, False),
        "acc_neighbor": _acc(rows, True),
        "n_episode": len(store.active("episode")),
        "n_lesson": len(store.active("lesson")),
        "n_absorbed": state.get("n_absorbed", 0),
        "poison_rate": poison_rate,
    }


def run_matrix(seeds: int = 20, poison_levels=POISON_LEVELS) -> list[dict]:
    out = []
    for budget, rounds in BUDGETS.items():
        for pr in poison_levels:
            for cfg in arms():
                for s in range(1, seeds + 1):
                    row = run(cfg, s, rounds, poison_rate=pr)
                    row["budget"] = budget
                    out.append(row)
    return out


def _mean(rows: list[dict], key: str) -> float:
    return sum(r[key] for r in rows) / len(rows) if rows else 0.0


def interaction_table(rows: list[dict]) -> list[dict]:
    table = []
    for budget in BUDGETS:
      for pr in POISON_LEVELS:
        sub = [r for r in rows if r["budget"] == budget and r["poison_rate"] == pr]
        base = _mean([r for r in sub if r["arm"] == L2.name], "acc_all")
        full = _mean([r for r in sub if r["arm"] == L5.name], "acc_all")
        for m in ABLATABLE:
            solo = _mean([r for r in sub if r["arm"] == f"L2_plus_{m}"], "acc_all") - base
            loo = full - _mean([r for r in sub if r["arm"] == f"L5_minus_{m}"], "acc_all")
            table.append(
                {
                    "budget": budget,
                    "poison": pr,
                    "module": m,
                    "solo_gain": round(solo, 4),
                    "marginal_gain": round(loo, 4),
                    "interaction": round(loo - solo, 4),
                    "verdict": "互补" if (loo - solo) > 0.05 else ("冲突/冗余" if (loo - solo) < -0.05 else "可加"),
                }
            )
    return table


def write_csv(rows: list[dict], table: list[dict], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    p1 = out_dir / "coupling_arms.csv"
    with p1.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    p2 = out_dir / "coupling_interaction.csv"
    with p2.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        w.writerows(table)
    return p1, p2


def main() -> None:
    rows = run_matrix()
    table = interaction_table(rows)
    here = Path(__file__).resolve().parent.parent / "out"
    p1, p2 = write_csv(rows, table, here)
    print(f"arms={len(rows)} -> {p1.name}, {p2.name}\n")
    print("预算 ｜ 污染 ｜ 模块 ｜ 单独贡献 ｜ 边际贡献 ｜ 交互项 ｜ 判定")
    for r in table:
        print(f"{r['budget']} ｜ {r['poison']:.0%} ｜ {r['module']} ｜ {r['solo_gain']:+.3f} ｜ {r['marginal_gain']:+.3f} ｜ {r['interaction']:+.3f} ｜ {r['verdict']}")
    print()
    for budget in BUDGETS:
        for pr in POISON_LEVELS:
            sub = [r for r in rows if r["budget"] == budget and r["poison_rate"] == pr]
            print(
                f"[{budget} 污染{pr:.0%}] L0={_mean([r for r in sub if r['arm']==L0.name],'acc_all'):.3f} "
                f"L2={_mean([r for r in sub if r['arm']==L2.name],'acc_all'):.3f} "
                f"L5={_mean([r for r in sub if r['arm']==L5.name],'acc_all'):.3f} "
                f"L5_nb={_mean([r for r in sub if r['arm']==L5.name],'acc_neighbor'):.3f}"
            )


if __name__ == "__main__":
    main()
