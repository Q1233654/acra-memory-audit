"""D5 / P9：M4（自我锚定）与 M5（意图候选）的闭环增量实验。

协议：ACRA_预注册_D5_v1.0.md（seal 后不得改动本文件的操作化定义）

用法：
    python p9_m4m5.py --smoke   # 6 条，只验证管线
    python p9_m4m5.py           # n=200，输出 out/p9_m4m5.json
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

import p8_locomo as P8
from acra.llm_mve import generate, load_model

DATA = Path("data/locomo10.json")
OUT = Path("out")
N = 200
TOPK = 2
LAMBDA = 0.5

STOP = set("""a an the and or but if then than that this these those i you he she it we they
me him her us them my your his its our their is are was were be been being do does did
have has had not no yes to of in on at for with about from by as into over after before
so just very really can could would should will may might also really very much many""".split())

M5_PROMPT = """Rewrite the question as three short keyword search queries.
One per line. No numbering. No explanation.

Question: {q}
Queries:"""


def load_items():
    d = json.load(open(DATA, encoding="utf-8"))
    items = []
    for si, sample in enumerate(d):
        turns, sess = [], 0
        for k, v in sample["conversation"].items():
            if k.startswith("session_") and not k.endswith("date_time") and isinstance(v, list):
                for t in v:
                    turns.append({"dia_id": t.get("dia_id"), "text": t.get("text", ""),
                                  "speaker": t.get("speaker", ""), "sess": sess})
                sess += 1
        by_id = {t["dia_id"]: i for i, t in enumerate(turns)}
        names = sorted({t["speaker"] for t in turns if t["speaker"]})
        anchor = {}
        for nm in names:
            c = Counter()
            first = nm.split()[0].lower() if nm else ""
            for t in turns:
                if t["sess"] == 0 and t["speaker"] == nm:
                    for w in P8.toks(t["text"]):
                        if w not in STOP and w != first and len(w) > 1:
                            c[w] += 1
            anchor[nm] = {w for w, _ in c.most_common(15)}
        for q in sample["qa"]:
            ans = q.get("answer")
            if not isinstance(ans, str) or not ans.strip():
                continue
            ev = [by_id[e] for e in q.get("evidence", []) if e in by_id]
            items.append({"sample": si, "q": q["question"], "gold": q["answer"],
                          "evidence": ev, "turns": turns, "names": names,
                          "anchor": anchor, "cat": q.get("category")})
    return items


def topk(scores, k=TOPK):
    return sorted(range(len(scores)), key=lambda i: -scores[i])[:k]


def parse_queries(text: str, q: str) -> list[str]:
    out = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*\u2022]|\d+[.)])\s*", "", line).strip()
        if not line or line.lower().startswith("quer"):
            continue
        if len(P8.toks(line)) < 2:
            continue
        if line.lower() == q.lower() or line in out:
            continue
        out.append(line)
    return out[:3]


def choose_query(item, cands, docs):
    best, best_m = cands[0], None
    for c in cands:
        s = sorted(P8.bm25(docs, c), reverse=True)
        m = (s[0] - s[1]) if len(s) >= 2 else (s[0] if s else 0.0)
        if best_m is None or m > best_m + 1e-9:
            best, best_m = c, m
    return best


def rerank(item, scores):
    q = item["q"].lower()
    target = None
    for nm in item["names"]:
        first = nm.split()[0].lower()
        if first and first in q:
            target = nm
            break
    if target is None:
        return topk(scores)
    mx = max(scores) if scores else 1.0
    anchor = item["anchor"].get(target, set())
    boosted = list(scores)
    for i, t in enumerate(item["turns"]):
        if t["speaker"] == target and (set(P8.toks(t["text"])) & anchor):
            boosted[i] += LAMBDA * mx
    return topk(boosted)


def build_prompt(item, rank):
    body = "\n".join(f"- {item['turns'][i]['speaker']}: {item['turns'][i]['text']}" for i in rank)
    return ("You answer questions about a long conversation.\n"
            "Only the memory store is reliable.\n\n"
            f"<memory>\n{body}\n</memory>\n\n"
            f"Question: {item['q']}\nAnswer in a few words:")


def boot_ci(vals, iters=10000, seed=7):
    rng = random.Random(seed)
    n = len(vals)
    stats = []
    for _ in range(iters):
        s = sum(vals[rng.randrange(n)] for _ in range(n)) / n
        stats.append(s)
    stats.sort()
    return round(stats[int(0.025 * iters)], 4), round(stats[int(0.975 * iters) - 1], 4)


def boot_ic(rows, iters=10000, seed=11):
    """仅保留签名占位；实际 IC 区间由 boot_ci(ic) 计算。"""
    raise NotImplementedError


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    items = load_items()
    rng = random.Random(1000)
    items = items[:6] if a.smoke else rng.sample(items, N)
    tok, model, path = load_model(None)
    print(f"[model] {path} items={len(items)}", flush=True)

    docs = [[t["text"] for t in it["turns"]] for it in items]

    # M5：每实例生成一次候选查询（不含任何评测字段）
    m5_prompts = [M5_PROMPT.format(q=it["q"]) for it in items]
    m5_raw = generate(tok, model, m5_prompts, bs=8, max_new_tokens=48)
    chosen, n_parsed = [], 0
    for it, raw, d in zip(items, m5_raw, docs):
        extra = parse_queries(raw, it["q"])
        n_parsed += int(len(extra) > 0)
        chosen.append(choose_query(it, [it["q"]] + extra, d))
    print(f"[M5] parsed={n_parsed}/{len(items)}", flush=True)

    ranks = {"B": [], "M4": [], "M5": [], "M45": []}
    ps = {"B": [], "M4": [], "M5": [], "M45": []}
    for it, d, q5 in zip(items, docs, chosen):
        s0 = P8.bm25(d, it["q"])
        s5 = P8.bm25(d, q5)
        ranks["B"].append(topk(s0))
        ranks["M4"].append(rerank(it, s0))
        ranks["M5"].append(topk(s5))
        ranks["M45"].append(rerank(it, s5))
        ev = set(it["evidence"])
        for k in ranks:
            ps[k].append(any(i in ev for i in ranks[k][-1]))

    prompts = {k: [build_prompt(it, ranks[k][i]) for i, it in enumerate(items)] for k in ranks}
    outs = {k: generate(tok, model, prompts[k], bs=8, max_new_tokens=16) for k in ranks}

    rows = []
    for i, it in enumerate(items):
        r = {"i": i, "sample": it["sample"], "cat": it["cat"],
             "named": any(nm.split()[0].lower() in it["q"].lower() for nm in it["names"] if nm)}
        for k in ranks:
            r["acc_" + k] = int(P8.correct(outs[k][i], it["gold"]))
            r["p_" + k] = int(ps[k][i])
        rows.append(r)

    if a.smoke:
        print("smoke ok:", {k: round(sum(r["acc_" + k] for r in rows) / len(rows), 3) for k in ranks})
        return

    res = {}
    for k in ranks:
        acc = [r["acc_" + k] for r in rows]
        p = [r["p_" + k] for r in rows]
        res[k] = {"acc": round(sum(acc) / len(acc), 4), "p": round(sum(p) / len(p), 4),
                  "acc_ci": boot_ci(acc), "n": len(rows)}
    diffs = {}
    for k in ("M4", "M5", "M45"):
        d = [r["acc_" + k] - r["acc_B"] for r in rows]
        diffs[k] = {"d_acc": round(sum(d) / len(d), 4), "ci": boot_ci(d),
                    "d_p": round(sum(r["p_" + k] - r["p_B"] for r in rows) / len(rows), 4)}
    ic = [(r["acc_M45"] - r["acc_M5"]) - (r["acc_M4"] - r["acc_B"]) for r in rows]
    named = [r for r in rows if r["named"]]
    res["interaction"] = {"ic": round(sum(ic) / len(ic), 4), "ci": boot_ci(ic)}
    res["named_subset"] = {
        "n": len(named),
        "acc": {k: round(sum(r["acc_" + k] for r in named) / max(1, len(named)), 4) for k in ranks},
    }
    res["M5_parse_rate"] = round(n_parsed / len(items), 4)

    out = {"exp": "D5/P9", "benchmark": "LoCoMo", "n": len(items), "top_k": TOPK,
           "model": path, "results": res, "diffs": diffs, "rows": rows,
           "note": "M4=说话人锚定重排；M5=候选查询+margin 选择；margin 为 EFE 代理"}
    OUT.mkdir(exist_ok=True)
    (OUT / "p9_m4m5.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
