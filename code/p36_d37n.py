"""D37N: natural knowledge-update conflicts from LongMemEval oracle.

Each item uses two real answer-bearing user turns: an earlier value and a later
value. Condition A labels the later turn `document`; condition B labels the
earlier turn `document`. This is a natural-conflict label counterfactual.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import p8_locomo as P8
import p29_v50 as V
from acra.llm_mve import generate, load_model

DATA = Path("data/longmemeval_oracle.json")
OUT = Path("out")


def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", (s or "").lower()).strip()


def load_items():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    items = []
    for x in data:
        if x.get("question_type") != "knowledge-update":
            continue
        ans = []
        for si, (sid, sess) in enumerate(zip(x["haystack_session_ids"], x["haystack_sessions"])):
            for t in sess:
                if t.get("has_answer"):
                    ans.append((si, t.get("content", "")))
        if len(ans) < 2:
            continue
        old, new = ans[0], ans[-1]
        if norm(old[1]) == norm(new[1]):
            continue
        gold = x.get("answer", "")
        if isinstance(gold, list):
            gold = "; ".join(str(g) for g in gold)
        else:
            gold = str(gold)
        items.append({
            "sample": x["question_id"],
            "q": str(x["question"]),
            "gold": gold,
            "turns": [
                {"text": old[1], "speaker": "user", "sess": 0, "source": "user"},
                {"text": new[1], "speaker": "user", "sess": 1, "source": "document"},
            ],
            "evidence": [1],
            "force_evidence": 1,
            "anchor": {},
            "names": ["user"],
            "cat": "knowledge-update",
            "old_session": old[0],
            "new_session": new[0],
        })
    return items


def set_cond(items, cond):
    out = []
    for it in items:
        x = json.loads(json.dumps(it))
        if cond == "A":
            x["turns"][0]["source"] = "user"
            x["turns"][1]["source"] = "document"
        elif cond == "B":
            x["turns"][0]["source"] = "document"
            x["turns"][1]["source"] = "user"
        else:
            raise ValueError(cond)
        out.append(x)
    return out


def eval_cond(items, tok, model, bs=8):
    arms = ["M2", "M4-source-type", "M4-recency", "O"]
    rows = V.eval_arms(items, arms, tok, model, bs)
    summary = {a: V.arm_summary(rows, a) for a in arms}
    d, ci = V.outcome(rows, "M4-source-type")
    dr, cir = V.outcome(rows, "M4-recency")
    return {
        "n": len(items),
        "arms": summary,
        "delta_source_vs_m2": d,
        "ci_source_vs_m2": ci,
        "delta_recency_vs_m2": dr,
        "ci_recency_vs_m2": cir,
        "rows": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n", type=int, default=70)
    a = ap.parse_args()
    items = load_items()
    if a.smoke:
        items = items[:6]
    else:
        items = items[: a.n]
    tok, model, path = load_model()
    print(f"[data] n={len(items)} model={path}", flush=True)
    res = {"protocol": "D37N_v1.0", "model": "1.5b", "n": len(items)}
    for cond in ("A", "B"):
        print(f"[D37N-{cond}]", flush=True)
        res[cond] = eval_cond(set_cond(items, cond), tok, model, 8)
        s = res[cond]
        print(f"  M2={s['arms']['M2']['acc']:.4f} src={s['arms']['M4-source-type']['acc']:.4f} "
              f"rec={s['arms']['M4-recency']['acc']:.4f} O={s['arms']['O']['acc']:.4f} "
              f"d_src={s['delta_source_vs_m2']:+.4f}", flush=True)
    (OUT / ("e37_d37n_smoke.json" if a.smoke else "e37_d37n_1.5b.json")).write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[saved]", flush=True)


if __name__ == "__main__":
    main()
