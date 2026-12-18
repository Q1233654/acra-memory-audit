"""D42 exploratory prompt sensitivity.

Runs three selector prompts on the same D42 candidate pools:
1. original: "best candidate"
2. answer_focus: "contains the specific answer, not merely same topic"
3. reverse: original prompt with reversed candidate order (position check)

This is exploratory; it does not change the sealed D42 verdict.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import p8_locomo as P8
import p29_v50 as V
import p31_v60 as P31
import p32_narrow as N
from acra.llm_mve import generate, load_model

OUT = Path("out")


def prompt_for(it, cand, kind):
    if kind == "reverse":
        cand = list(reversed(cand))
    lines = []
    for j, idx in enumerate(cand, 1):
        t = it["turns"][idx]
        text = re.sub(r"\s+", " ", t.get("text", "")).strip()[:300]
        lines.append(f"{j}. {t.get('speaker', '')}: {text}")
    head = "You are selecting a memory passage that answers the question."
    if kind == "answer_focus":
        head = ("You are selecting the memory passage that contains the specific answer to the question. "
                "Do not select a passage merely because it is on the same topic.")
    return (
        head + "\n"
        f"Question: {it['q']}\n\n"
        "Candidates:\n" + "\n".join(lines) +
        "\n\nReply with the number of the best candidate only."
    )


def run_variant(items, scores, tok, model, kind, bs=8):
    cands, prompts = [], []
    for it, sc in zip(items, scores):
        cand = V.topk(sc, min(8, len(sc)))
        forced = it.get("force_evidence")
        if forced is not None and forced not in cand:
            if len(cand) >= 8:
                cand[-1] = forced
            else:
                cand.append(forced)
        cands.append(cand)
        prompts.append(prompt_for(it, cand, kind))

    t0 = time.perf_counter()
    raw_sel = generate(tok, model, prompts, max_new_tokens=4, bs=bs)
    sel_time = time.perf_counter() - t0

    selected, fallback = [], []
    for it, cand, raw in zip(items, cands, raw_sel):
        k = N.parse_choice(raw)
        if k is None or k >= len(cand):
            selected.append(cand[0] if cand else None)
            fallback.append(True)
        else:
            selected.append(cand[k])
            fallback.append(False)

    ans_prompts = [V.prompt(it, idx) for it, idx in zip(items, selected)]
    t1 = time.perf_counter()
    raw_ans = generate(tok, model, ans_prompts, max_new_tokens=8, bs=bs)
    ans_time = time.perf_counter() - t1

    rows = []
    for it, idx, raw, fb, pred in zip(items, selected, raw_sel, fallback, raw_ans):
        pred = V.clean(pred)
        rows.append({
            "sample": it["sample"],
            "q": it["q"],
            "gold": it["gold"],
            "ok": P8.correct(pred, it["gold"]),
            "p1": V.is_hit(it, idx),
            "pred": pred,
            "idx": idx,
            "selector_raw": raw,
            "selector_fallback": fb,
        })

    acc = sum(r["ok"] for r in rows) / len(rows)
    p1 = sum(r["p1"] for r in rows) / len(rows)
    return {
        "kind": kind,
        "n": len(rows),
        "acc": round(acc, 4),
        "p1": round(p1, 4),
        "fallback_rate": round(sum(fallback) / len(fallback), 4),
        "selector_time_s": round(sel_time, 2),
        "answer_time_s": round(ans_time, 2),
        "rows": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    n = 6 if a.smoke else 150

    tok, model, path = load_model()
    base = P31.base_items(n=n, smoke=a.smoke)
    items = [P31.set_labels(it, "A") for it in base]
    scores = [P8.bm25([t["text"] for t in it["turns"]], it["q"]) for it in items]
    print(f"[data] n={len(items)} model={path}", flush=True)

    res = {"exploratory": True, "model": "1.5b", "n": len(items), "variants": {}}
    for kind in ("original", "answer_focus", "reverse"):
        print(f"[variant] {kind}", flush=True)
        res["variants"][kind] = run_variant(items, scores, tok, model, kind)
        print(f"  acc={res['variants'][kind]['acc']:.4f} p1={res['variants'][kind]['p1']:.4f} "
              f"fallback={res['variants'][kind]['fallback_rate']:.4f}", flush=True)

    OUT.mkdir(exist_ok=True)
    p = OUT / ("e36_d42_sensitivity_smoke.json" if a.smoke else "e36_d42_sensitivity.json")
    p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {p}", flush=True)


if __name__ == "__main__":
    main()
