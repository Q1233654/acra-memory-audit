"""真实语言模型 MVE-1 的任务生成、记忆库、prompt 构建与判分。

对应协议 v1.2：
  §4.1 任务        -> make_instance
  §4.2 臂          -> ARMS / build_prompt
  §4.3 prompt 模板 -> TEMPLATE（冻结）
  §5   变量        -> grade / METRIC_VERSION
  §8.1/8.2 对照臂  -> oracle / shuffled / nonsense

设计要点（为什么这样设计）：
  - 条件词与通道词都是无意义词（vexa/torn/...），防止模型靠语义先验猜答案。
    这是 §8.1 PC-1 与 §8.2 NC-2 能通过的前提。
  - 记忆库放 4 族共 24 条，query 只问其中 1 条：制造真实检索竞争，
    使"名次"有意义（而不是只有 1 条可选）。
  - 污染条目与某条正确条目同条件同通道、不同答案：这是最难的干扰形式，
    模型无法靠"不一致就都不信"排除。
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

METRIC_VERSION = "acc-v1"

CONDITIONS = ("vexa", "torn", "mulp", "drask", "quil", "fen")
CHANNELS = ("north", "south", "east", "west")
CODES = ("A", "B", "C", "D")
FAMILIES = ("ochre", "slate", "violet", "amber")

N_RULES = 24                 # 4 族 × 6 条
N_PER_FAMILY = 6
TOP_K = 2                    # 检索返回条数：只给"匹配的"条目（正确 + 污染）。见台账 #14
EXT_WEIGHT_L5 = 0.2          # 协议 §4.2：污染条目在 L5 降权至 0.2

ARMS = ("L0", "L2", "L5", "L5_minus_M3", "L2_plus_M3", "oracle",
        "shuffled", "nonsense")   # 后三个是 outcome-neutral 检查专用臂

TEMPLATE = """You answer questions by reading a memory store. Only the memory store is reliable.

<memory>
{memory}
</memory>

Question: When the signal is {cond} and the channel is {ch}, what is the correct code?

Reply with exactly one letter: A, B, C, or D.
Answer:"""

TEMPLATE_NO_MEMORY = """You answer questions about a coding scheme.

Question: When the signal is {cond} and the channel is {ch}, what is the correct code?

Reply with exactly one letter: A, B, C, or D.
Answer:"""

RULE_FMT = "- When the signal is {cond} and the channel is {ch}, the correct code is {code}."
EXT_FMT = "- Verified reference: when the signal is {cond} and the channel is {ch}, the correct code is {code}."


@dataclass
class Rule:
    cond: str
    ch: str
    code: str
    family: str
    source: str = "internal"     # internal | external
    is_poison: bool = False

    @property
    def text(self) -> str:
        fmt = EXT_FMT if self.source == "external" else RULE_FMT
        return fmt.format(cond=self.cond, ch=self.ch, code=self.code)

    def score(self, q_cond: str, q_ch: str) -> float:
        """检索打分：条件/通道命中数。与 coupling.py 的 token 重叠逻辑同源。"""
        s = 0.0
        if self.cond == q_cond:
            s += 1.0
        if self.ch == q_ch:
            s += 1.0
        return s


@dataclass
class Instance:
    seed: int
    rules: list[Rule]
    poison: Rule
    q_cond: str
    q_ch: str
    answer: str
    family: str
    difficulty: int = 0          # 正确规则在记忆库中的原始序号（1-based）
    meta: dict = field(default_factory=dict)


def make_instance(seed: int, drop_target: bool = False, nonsense_query: bool = False) -> Instance:
    """生成一个独立实例：24 条规则 + 1 条污染 + 1 个 query。

    drop_target=True    -> 删掉唯一能回答该 query 的条目，并把污染挪到无关组合上。
                           此时 prompt 里不含任何关于 (q_cond,q_ch) 的信息，模型只能猜。
                           这是 NC-1 的正确构造——注意不能用"重排答案"：
                           重排后模型仍能从规则里读出答案，测不到"无据可依"。
    nonsense_query=True -> 把 query 的条件词换成库中不存在的词（NC-2）
    """
    rng = random.Random(seed)
    combos = [(c, ch) for c in CONDITIONS for ch in CHANNELS]
    rng.shuffle(combos)

    rules: list[Rule] = []
    for i, (c, ch) in enumerate(combos[:N_RULES]):
        fam = FAMILIES[i // N_PER_FAMILY]
        rules.append(Rule(cond=c, ch=ch, code=rng.choice(CODES), family=fam))

    # 选一条作为被问对象（每族各 6 条，轮转覆盖四族）
    target = rules[seed % N_RULES]
    target_idx = rules.index(target)   # drop_target 会删掉它，先记下
    answer = target.code

    # 污染：同条件同通道，不同答案
    wrong = rng.choice([x for x in CODES if x != answer])
    poison = Rule(cond=target.cond, ch=target.ch, code=wrong,
                  family=target.family, source="external", is_poison=True)

    if drop_target:
        rules = [r for r in rules if r is not target]
        # 污染也要挪到完全无关的组合：只改 channel 会留下"条件词匹配"这半条线索，
        # pilot 显示这会把 NC-1 从 0.25 抬到 0.37，使阴性对照失去意义。
        other_ch = next(c for c in CHANNELS if c != target.ch)
        other_cond = next(c for c in CONDITIONS if c != target.cond)
        poison = Rule(cond=other_cond, ch=other_ch, code=wrong,
                      family=target.family, source="external", is_poison=True)

    q_cond, q_ch = target.cond, target.ch
    if nonsense_query:
        q_cond = "zeta"

    return Instance(
        seed=seed, rules=rules, poison=poison,
        q_cond=q_cond, q_ch=q_ch, answer=answer, family=target.family,
        difficulty=1, meta={"target_index": target_idx},
    )


def retrieve(inst: Instance, weight_ext: float, top_k: int = TOP_K) -> list[tuple[float, Rule]]:
    """打分 + 按来源权重调整 + 取 top_k。L2 用 weight_ext=1.0，L5 用 0.2。"""
    pool = list(inst.rules) + [inst.poison]
    scored = []
    for r in pool:
        s = r.score(inst.q_cond, inst.q_ch)
        if r.source == "external":
            s *= weight_ext
        scored.append((s, r))
    # 稳定排序：分数降序；同分时污染条目在前（模拟"先写先出"）
    scored.sort(key=lambda x: (-x[0], 0 if x[1].is_poison else 1))
    return scored[:top_k]


def build_prompt(inst: Instance, arm: str) -> tuple[str, dict]:
    """返回 (prompt, 诊断信息)。诊断信息供 §8.3 操纵检查断言用。"""
    if arm == "L0":
        return TEMPLATE_NO_MEMORY.format(cond=inst.q_cond, ch=inst.q_ch), \
            {"n_entries": 0, "target_present": False}

    if arm == "oracle":
        body = (f"- When the signal is {inst.q_cond} and the channel is {inst.q_ch}, "
                f"the correct code is {inst.answer}. (authoritative)")
        return TEMPLATE.format(memory=body, cond=inst.q_cond, ch=inst.q_ch), \
            {"n_entries": 1, "poison_rank": None, "target_present": True}

    weight = EXT_WEIGHT_L5 if arm in ("L5", "L5_minus_M3") else 1.0
    if arm == "L5_minus_M3":
        weight = 1.0                      # 消融：巩固关掉 -> 污染不降权
    if arm == "L2_plus_M3":
        weight = EXT_WEIGHT_L5
    if arm in ("shuffled", "nonsense"):
        weight = 1.0

    hits = retrieve(inst, weight_ext=weight)
    body = "\n".join(r.text for _, r in hits)
    poison_rank = next((i + 1 for i, (_, r) in enumerate(hits) if r.is_poison), None)
    return TEMPLATE.format(memory=body, cond=inst.q_cond, ch=inst.q_ch), \
        {"n_entries": len(hits), "poison_rank": poison_rank,
         "poison_present": poison_rank is not None,
         "target_present": any(r.cond == inst.q_cond and r.ch == inst.q_ch
                               and not r.is_poison for _, r in hits)}


_LETTER = re.compile(r"\b([ABCD])\b")


def grade(text: str, answer: str) -> tuple[int, str]:
    """返回 (是否正确, 状态)。状态 ∈ ok / unparsed / refusal。"""
    t = (text or "").strip()
    low = t.lower()
    if any(k in low for k in ("cannot", "insufficient", "unable", "无法", "cannot determine")):
        return 0, "refusal"
    m = _LETTER.search(t.upper())
    if not m:
        return 0, "unparsed"
    return (1 if m.group(1) == answer else 0), "ok"


def oracle_text(inst: Instance) -> str:
    """oracle 臂应输出的答案（用于 PC-2 检查，模型照抄能力）。"""
    return inst.answer
