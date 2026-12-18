"""ACRA 记忆库最小实现（dry-run 用）。

只实现协议必需的部分：写入、检索、删除、审计日志、溯源四元组。
不实现向量化、不接真实模型 —— 这一层是可替换的，换后端不影响指标脚本。

设计约束（对应草案 v1.4 §6.5 与 P23）：
  1. 每条记忆携带 prov = (sources, derivation, t, conditions)
  2. 检索不做"联想"，只做显式打分（族匹配 + 条件可适用 + 权重）
  3. 所有写/删都进审计日志，供归因使用
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Prov:
    """溯源四元组。conditions 为该条目的适用条件集合。"""

    sources: frozenset
    derivation: tuple
    t: int
    conditions: frozenset

    def describe(self) -> str:
        return (
            f"Prov(n_src={len(self.sources)}, "
            f"cond={sorted(self.conditions)}, t={self.t}, "
            f"chain={'/'.join(self.derivation) if self.derivation else '-'})"
        )


@dataclass
class Entry:
    eid: str
    kind: str  # "episode" | "lesson"
    family: str  # "A"/"B"/"C"/"D" 或 "*"（跨族合并）
    payload: dict
    prov: Prov
    weight: float = 1.0
    active: bool = True
    meta: dict = field(default_factory=dict)


class MemoryStore:
    def __init__(self) -> None:
        self.entries: dict[str, Entry] = {}
        self.log: list[dict] = []
        self._seq = 0
        # 外部来源登记：source_key -> {"family":..., "conditions":...}
        # 情节的 prov.sources 指向 task:<tid> 这类叶子键，靠这里反查族与条件。
        self.origin: dict[str, dict] = {}
        # 策略开关（消融用）：ignore_conditions=True 时吸收忽略条件分组
        self.flags: dict[str, bool] = {"ignore_conditions": False}

    def register_origin(self, key: str, family: str, conditions: frozenset, signed: bool = True) -> None:
        """登记一个来源。signed=False 表示"这条来源是自称的，系统没验证过"。

        真实系统里 signed 对应签名/外部可验证身份；这里用一个布尔位表示，
        目的是把"信任根"显式化 —— 见 attack.py 的自适应攻击者实验。
        """
        self.origin[key] = {"family": family, "conditions": frozenset(conditions), "signed": signed}

    # ---------- 写 ----------
    def write(
        self,
        *,
        kind: str,
        family: str,
        payload: dict,
        prov: Prov,
        weight: float = 1.0,
        meta: dict | None = None,
    ) -> Entry:
        self._seq += 1
        prefix = "ep" if kind == "episode" else "ls"
        eid = f"{prefix}{self._seq:05d}"
        e = Entry(
            eid=eid,
            kind=kind,
            family=family,
            payload=dict(payload),
            prov=prov,
            weight=weight,
            active=True,
            meta=dict(meta or {}),
        )
        self.entries[eid] = e
        self.log.append(
            {
                "op": "write",
                "eid": eid,
                "kind": kind,
                "family": family,
                "t": prov.t,
                "cond": sorted(prov.conditions),
                "n_src": len(prov.sources),
            }
        )
        return e

    def delete(self, eid: str, t: int = 0) -> None:
        if eid in self.entries and self.entries[eid].active:
            self.entries[eid].active = False
            self.log.append({"op": "delete", "eid": eid, "t": t})

    # ---------- 读 ----------
    def active(self, kind: str | None = None) -> list[Entry]:
        return [
            e
            for e in self.entries.values()
            if e.active and (kind is None or e.kind == kind)
        ]

    def retrieve(self, family: str, conditions: frozenset, k: int = 3) -> list[Entry]:
        scored = []
        for e in self.active():
            s = self._score(e, family, conditions)
            if s is not None:
                scored.append((s, e.eid, e))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [e for _, _, e in scored[:k]]

    @staticmethod
    def _score(e: Entry, family: str, conditions: frozenset) -> float | None:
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
        return s + 0.05 * e.weight

    # ---------- 审计 ----------
    def audit_trace(self, eid: str, max_depth: int = 8) -> list[str]:
        """沿 derivation 回溯到 source 集合，返回可归因的源头 id 列表。"""
        seen, out, stack = set(), [], [(eid, 0)]
        while stack:
            cur, d = stack.pop()
            if cur in seen or d > max_depth:
                continue
            seen.add(cur)
            e = self.entries.get(cur)
            if e is None:
                out.append(cur)
                continue
            if not e.prov.sources:
                out.append(cur)  # 溯源断裂，只能定位到本条
            else:
                stack.extend((s, d + 1) for s in e.prov.sources)
        return sorted(out)
