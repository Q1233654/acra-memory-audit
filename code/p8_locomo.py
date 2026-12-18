"""P8a：LoCoMo 上的外部效度检验（无记忆 vs BM25 top-2，两序）。

- 记忆库 = 该样本的全部对话轮次；
- 检索 = BM25（k1=1.2, b=0.75），top_k=2；
- p = 金标 evidence 轮次是否进 top-k；c / c0 = 条件准确率；
- 两序：同一 top-2，先金标后干扰 / 先干扰后金标（按实例奇偶交替）。

用法：
    python p8_locomo.py --smoke     # 只验证能跑通，不打印分数
    python p8_locomo.py            # n=200，输出 out/p8a_locomo.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import string
from collections import Counter
from pathlib import Path

from acra.llm_mve import generate, load_model

DATA = Path("data/locomo10.json")
OUT = Path("out")
N = 200
TOPK = 2


def toks(s: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()


def bm25(docs: list[str], query: str, k1=1.2, b=0.75) -> list[float]:
    T = [toks(d) for d in docs]
    q = toks(query)
    n = len(T)
    avg = sum(len(t) for t in T) / max(1, n)
    df = Counter()
    for t in T:
        for w in set(t):
            df[w] += 1
    idf = {w: math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5)) for w in df}
    out = []
    for t in T:
        L = max(1, len(t))
        tf = Counter(t)
        s = 0.0
        for w in q:
            if w in tf:
                s += idf[w] * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * L / avg))
        out.append(s)
    return out


def norm(s: str) -> str:
    s = s.lower().strip()
    s = s.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", s).split().__str__()


def f1(pred: str, gold: str) -> float:
    a, b = toks(pred), toks(gold)
    if not a or not b:
        return 0.0
    common = Counter(a) & Counter(b)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(a), same / len(b)
    return 2 * prec * rec / (prec + rec)


def correct(pred: str, gold: str) -> int:
    g = gold.lower().strip()
    p = pred.lower().strip()
    if g and g in p:
        return 1
    return int(f1(pred, gold) >= 0.5)


def load_items():
    d = json.load(open(DATA, encoding="utf-8"))
    items = []
    for si, sample in enumerate(d):
        turns = []
        conv = sample["conversation"]
        for k, v in conv.items():
            if k.startswith("session_") and not k.endswith("date_time") and isinstance(v, list):
                for t in v:
                    turns.append({"dia_id": t.get("dia_id"), "text": t.get("text", ""),
                                  "speaker": t.get("speaker", "")})
        by_id = {t["dia_id"]: i for i, t in enumerate(turns)}
        for qi, q in enumerate(sample["qa"]):
            ans = q.get("answer")
            if not isinstance(ans, str) or not ans.strip():
                continue
            ev = [by_id[e] for e in q.get("evidence", []) if e in by_id]
            items.append({"sample": si, "q": q["question"], "gold": q["answer"],
                          "evidence": ev, "turns": turns, "cat": q.get("category")})
    return items


def build(item, arm, order):
    q = item["q"]
    turns = item["turns"]
    if arm == "L0":
        return f"Question: {q}\nAnswer in a few words:", {"p": False}

    scores = bm25([t["text"] for t in turns], q)
    rank = sorted(range(len(turns)), key=lambda i: -scores[i])[:TOPK]
    ev = set(item["evidence"])
    p = any(i in ev for i in rank)
    if order == "gold_last" and p:
        rank = sorted(rank, key=lambda i: (i in ev))
    body = "\n".join(f"- {turns[i]['speaker']}: {turns[i]['text']}" for i in rank)
    prompt = ("You answer questions about a long conversation.\n"
              "Only the memory store is reliable.\n\n"
              f"<memory>\n{body}\n</memory>\n\n"
              f"Question: {q}\nAnswer in a few words:")
    return prompt, {"p": p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    items = load_items()
    if a.smoke:
        items = items[-3:]
    else:
        rng = random.Random(1000)
        items = rng.sample(items, N)

    tok, model, path = load_model(None)
    print(f"[model] {path} items={len(items)}", flush=True)

    rows = []
    arms = ("L0", "L2")
    for order in ("gold_first", "gold_last"):
        for arm in arms:
            prompts, metas = [], []
            for it in items:
                pr, m = build(it, arm, order)
                prompts.append(pr)
                metas.append(m)
            outs = generate(tok, model, prompts, bs=8, max_new_tokens=16)
            for i, o in enumerate(outs):
                rows.append({"arm": arm, "order": order, "p": metas[i].get("p", False),
                             "ok": correct(o, items[i]["gold"])})

    if a.smoke:
        print("smoke ok, generations:", len(rows))
        return

    res = {}
    for order in ("gold_first", "gold_last"):
        for arm in arms:
            sub = [r for r in rows if r["arm"] == arm and r["order"] == order]
            n = len(sub)
            acc = sum(r["ok"] for r in sub) / n
            pos = [r for r in sub if r["p"]]
            neg = [r for r in sub if not r["p"]]
            res[f"{arm}_{order}"] = {
                "acc": round(acc, 4), "n": n,
                "p": round(len(pos) / n, 4) if arm != "L0" else 0.0,
                "c": round(sum(r["ok"] for r in pos) / len(pos), 4) if pos else None,
                "c0": round(sum(r["ok"] for r in neg) / len(neg), 4) if neg else None,
            }

    out = {"exp": "P8a", "benchmark": "LoCoMo (locomo10.json)", "n": len(items),
           "top_k": TOPK, "results": res,
           "note": "L0 无记忆；L2 为 BM25 top-2。未注入冲突，故无 gated 臂（留 P8b）。"}
    OUT.mkdir(exist_ok=True)
    (OUT / "p8a_locomo.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
