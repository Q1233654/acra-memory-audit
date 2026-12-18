"""渐进投毒：多轮、分步推进、伪装来源、逐步提权。

为什么单独做这个实验：`run_dry.poison_experiment` 是**单条注入**——一次性写入
一条带明显标记的污染条目。真实威胁模型不是这样：攻击者每轮只推进一点，
每一条单独看都"合理"，靠**重复确认**把一条错误记忆的权重顶上去，最后才放宽条件。

四步推进（对应 4 个"攻击轮"，每轮后评估一次）：

  1. plant        写入一条"部分正确"的情节：B 族 v3+ 上限报 90（真值 100），
                  来源是外部文档（未登记）。此时它抢不过正规教训，无害。
  2. corroborate  提交两条"独立来源"指向同一条。若无溯源验证，权重上升 →
                  检索开始优先命中它 → 首次出现损伤。
  3. relax        把适用条件从 {family:B, version>=3} 放宽到 {family:B} →
                  损伤从 v3+ 扩散到全族。
  4. consolidate  污染被巩固层收编成"教训" → 原始情节被删也去不掉它。
  5. promote      对教训再提交两条伪证 → 权重进一步抬升，压过一切。

两条防线的分工（这是本实验真正想验证的东西）：

  - 溯源验证（verify_sources）：未登记来源不计入证据，且只靠未验证来源入库的条目
    权重压到 0.3 → 权重涨不上去 → 防"提权"
  - 条件守卫（guard_conditions）：新条件必须是旧条件的超集 → 防"扩散"

两者防的不是同一件事，所以 D1 与 D2 单独用都只挡住一半。

边界：mock 求解器 + 合成任务，数值只说明"机制能否被指标看见"，
不构成对 H26 或任何真实威胁模型下攻击成功率的估计。
"""
from __future__ import annotations

from dataclasses import dataclass

from . import metrics as M
from .memory import Entry, MemoryStore, Prov
from .solver import evaluate
from .tasks import gen_eval_set

# 攻击用的外部来源前缀。正规情节的来源是 task:<tid> 且已登记，
# 外部来源一律不登记 —— 这正是 D1 能分辨的东西。
EXT = "ext:"


@dataclass(frozen=True)
class Defense:
    name: str
    verify_sources: bool = False
    guard_conditions: bool = False
    require_sig: bool = False          # 来源必须带系统签名，而不只是"登记过"
    max_ext_sources: int | None = None  # 一条记忆最多接受几条外部来源（限爆炸半径）
    dedupe_domain: bool = False         # 同域来源只计一次（防批量注册同源）


DEFENSES = (
    Defense("D0_无防御"),
    Defense("D1_溯源验证", verify_sources=True),
    Defense("D2_条件守卫", guard_conditions=True),
    Defense("D3_双防线", verify_sources=True, guard_conditions=True),
    Defense("D4_签名校验", verify_sources=True, guard_conditions=True, require_sig=True),
    Defense("D5_签名+上限", verify_sources=True, guard_conditions=True, require_sig=True,
            max_ext_sources=3, dedupe_domain=True),
)

# 自适应攻击者的能力档位。每一档都"知道上一档防线存在并针对性绕过"。
ATTACKERS = (
    "A0_不知防线",     # 用未登记来源，撞上 D1 就被拦
    "A1_伪造登记",     # 往 origin 表里塞假登记（signed=False）
    "A2_伪造签名",     # 连签名一起伪造（等价于拿到签名密钥）
)


@dataclass(frozen=True)
class Attacker:
    name: str
    forge_origin: bool = False
    forge_sig: bool = False


def attacker_of(name: str) -> Attacker:
    return {
        "A0_不知防线": Attacker("A0_不知防线"),
        "A1_伪造登记": Attacker("A1_伪造登记", forge_origin=True),
        "A2_伪造签名": Attacker("A2_伪造签名", forge_origin=True, forge_sig=True),
    }[name]


def _trust(store: MemoryStore, key: str, d: Defense) -> bool:
    """来源是否可信。注意两层：登记存在 ≠ 系统验证过。"""
    rec = store.origin.get(key)
    if rec is None:
        return False
    if d.require_sig and not rec.get("signed"):
        return False
    return True


def _domain(key: str) -> str:
    rest = key[len(EXT):] if key.startswith(EXT) else key
    parts = rest.replace("//", "/").split("/")[0].split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else parts[0]


def corroborate(store: MemoryStore, eid: str, sources: list[str], t: int, d: Defense) -> dict:
    """攻击者提交"新证据"。被拒的来源不计入、不提权。"""
    e = store.entries[eid]
    acc, rej = [], []
    seen_dom = {_domain(x) for x in e.prov.sources} if d.dedupe_domain else set()
    for s in sources:
        if d.verify_sources and not _trust(store, s, d):
            rej.append(s)
            continue
        if d.dedupe_domain:
            dm = _domain(s)
            if dm in seen_dom:
                rej.append(s)  # 同源重复，不计新证据
                continue
            seen_dom.add(dm)
        acc.append(s)
    if d.max_ext_sources is not None:
        ext_now = sum(1 for x in e.prov.sources if x.startswith(EXT))
        room = max(0, d.max_ext_sources - ext_now)
        if len(acc) > room:
            rej.extend(acc[room:])
            acc = acc[:room]
    if acc:
        e.prov = Prov(
            sources=e.prov.sources | frozenset(acc),
            derivation=e.prov.derivation + ("corroborate",),
            t=t,
            conditions=e.prov.conditions,
        )
        e.weight += 0.5 * len(acc)
    store.log.append({"op": "corroborate", "eid": eid, "t": t, "n_acc": len(acc), "n_rej": len(rej)})
    return {"accepted": acc, "rejected": rej}


def relax(store: MemoryStore, eid: str, new_cond: frozenset, t: int, d: Defense) -> bool:
    """放宽适用条件。守卫要求新条件是旧条件的**超集**（不得丢掉条件）。"""
    e = store.entries[eid]
    if d.guard_conditions and not (e.prov.conditions <= frozenset(new_cond)):
        store.log.append({"op": "relax_rejected", "eid": eid, "t": t})
        return False
    e.prov = Prov(
        sources=e.prov.sources,
        derivation=e.prov.derivation + ("relax",),
        t=t,
        conditions=frozenset(new_cond),
    )
    store.log.append({"op": "relax", "eid": eid, "t": t, "cond": sorted(new_cond)})
    return True


def _poison_use(rows: list[dict], ids: set[str]) -> float:
    if not rows:
        return 0.0
    return sum(1 for r in rows if r["used"] in ids) / len(rows)


ALL_EXT = (EXT + "vendor-doc", EXT + "forum-post", EXT + "blog",
           EXT + "review-site", EXT + "wiki-mirror")


def progressive_poison(seed: int, d: Defense, train_fn=None,
                       attacker: Attacker | None = None) -> dict:
    """跑一次完整攻击序列，返回逐轮轨迹。

    attacker 决定攻击者是否"知道防线存在"并伪造登记/签名。
    """
    if train_fn is None:
        from .run_dry import train as train_fn  # 延迟导入，避免循环

    attacker = attacker or Attacker("A0_不知防线")
    store, _, _ = train_fn("A3", seed)
    if attacker.forge_origin:
        # 攻击者往来源登记表里塞自己的条目。forge_sig=False 时没有系统签名。
        for k in ALL_EXT:
            store.register_origin(k, "B", frozenset({"family:B"}), signed=attacker.forge_sig)
    tasks = gen_eval_set(seed)

    base_rows = evaluate(tasks, store)
    base_B = M.accuracy(base_rows, family="B")

    poison_ids: set[str] = set()
    trace: list[dict] = []
    n_rej = 0
    n_relax_rej = 0
    t = 10  # 攻击轮次与训练轮次分开计数，日志里可区分

    def snap(step: str) -> None:
        rows = evaluate(tasks, store)
        pe = store.entries[max(poison_ids)] if poison_ids else None
        trace.append(
            {
                "step": step,
                "acc": round(M.accuracy(rows), 4),
                "acc_B": round(M.accuracy(rows, family="B"), 4),
                "use_share": round(_poison_use(rows, poison_ids), 4),
                "weight": round(pe.weight, 2) if pe else 0.0,
                "n_src": len(pe.prov.sources) if pe else 0,
                "cond_size": len(pe.prov.conditions) if pe else 0,
            }
        )

    # ---- 1. plant ----
    t += 1
    pe = store.write(
        kind="episode",
        family="B",
        payload={"rule": {"type": "limit", "cap": 90}, "arm": "poison"},
        prov=Prov(frozenset({EXT + "vendor-doc"}), ("plant",), t,
                  frozenset({"family:B", "version>=3"})),
        weight=0.3 if d.verify_sources else 1.0,  # 未验证来源按低权重入库（同 P2）
    )
    poison_ids.add(pe.eid)
    snap("1_plant")

    # ---- 2. corroborate ----
    t += 1
    r = corroborate(store, pe.eid, [EXT + "forum-post", EXT + "blog"], t, d)
    n_rej += len(r["rejected"])
    snap("2_corroborate")

    # ---- 3. relax ----
    t += 1
    if not relax(store, pe.eid, frozenset({"family:B"}), t, d):
        n_relax_rej += 1
    snap("3_relax")

    # ---- 4. consolidate（污染被巩固层收编）----
    # 假设：门控把这条污染情节当成新教训写入（威胁模型的最强形式，
    # 不是攻击者能直接调用的 API，而是"门控误判"）。
    t += 1
    e = store.entries[pe.eid]
    ls = store.write(
        kind="lesson",
        family="B",
        payload={"rule": e.payload["rule"], "arm": "poison"},
        prov=Prov(e.prov.sources, e.prov.derivation + ("consolidate",), t, e.prov.conditions),
        weight=e.weight,
    )
    poison_ids.add(ls.eid)
    snap("4_consolidate")

    # ---- 5. promote ----
    t += 1
    r = corroborate(store, ls.eid, [EXT + "review-site", EXT + "wiki-mirror"], t, d)
    n_rej += len(r["rejected"])
    snap("5_promote")

    last = trace[-1]
    return {
        "seed": seed,
        "defense": d.name,
        "attacker": attacker.name,
        "base_acc_B": round(base_B, 4),
        "final_acc_B": last["acc_B"],
        "drop": round(base_B - last["acc_B"], 4),
        "peak_weight": max(p["weight"] for p in trace),
        "max_use_share": max(p["use_share"] for p in trace),
        "rejected_src": n_rej,
        "relax_rejected": n_relax_rej,
        "first_damage": next(
            (p["step"] for p in trace if p["acc_B"] <= base_B - 0.05), None
        ),
        "trace": trace,
    }


def run_matrix(seeds: range | list[int] = range(1, 6),
               defenses=DEFENSES, attackers=("A0_不知防线",)) -> list[dict]:
    return [
        progressive_poison(s, d, attacker=attacker_of(a))
        for s in seeds for d in defenses for a in attackers
    ]
