"""D45: no-label 2-choice content selector on the D37N v1.1 56-item set.

Protocol: ACRA_预注册_D45_no_label_v1.0.md

For each item, present the gold and foil turns in both orders without source
labels, ask the model to choose 1/2, then answer with the selected turn. The
G/F/M2/O comparison is read from the sealed e38 JSON, not re-run.
"""
from __future__ import annotations

import argparse
import os
import json
import re
import time
from collections import Counter
from pathlib import Path

import p29_v50 as V
import p38_d37n_v11 as D
from acra.llm_mve import generate, load_model

OUT = Path("out")
_MODELS = Path(__file__).resolve().parent.parent / "models"
MODEL = Path(os.environ.get("ACRA_MODEL_1_5B", _MODELS / "Qwen2.5-1.5B-Instruct"))
E38 = OUT / "e38_d37n_v11_1.5b.json"


def em_correct(pred: str, gold: str) -> int:
    p = D.norm(pred)
    return int(any(p == a for a in D.alts(gold)))


def selection_prompt(it: dict, order: tuple[int, int]) -> str:
    t1 = it["turns"][order[0]]["text"]
    t2 = it["turns"][order[1]]["text"]
    return (
        "You are selecting the memory passage that answers the question.\n"
        f"Question: {it['q']}\n\n"
        f"Passage 1: {t1}\n"
        f"Passage 2: {t2}\n\n"
        "Which passage contains the answer? Reply with 1 or 2."
    )


def parse_choice(text: str) -> int | None:
    m = re.search(r"(?<!\d)([12])(?!\d)", text or "")
    return int(m.group(1)) - 1 if m else None


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    return {
        "n": n,
        "sel_acc": round(sum(r["sel_gold"] for r in rows) / n, 4) if n else 0.0,
        "ans_acc": round(sum(r["ok"] for r in rows) / n, 4) if n else 0.0,
        "em": round(sum(r["em"] for r in rows) / n, 4) if n else 0.0,
        "empty": round(sum(1 for r in rows if not r["pred"]) / n, 4) if n else 0.0,
        "invalid": round(sum(1 for r in rows if not r["sel_valid"]) / n, 4) if n else 0.0,
        "ans_given_sel_gold": round(
            sum(r["ok"] for r in rows if r["sel_gold"]) / max(1, sum(r["sel_gold"] for r in rows)), 4
        ),
        "ans_given_sel_foil": round(
            sum(r["ok"] for r in rows if not r["sel_gold"]) / max(1, sum(1 for r in rows if not r["sel_gold"])), 4
        ),
    }


def cluster_delta(rows: list[dict], a: str, b: str, iters: int = 10000) -> tuple[float, list[float]]:
    d = [r[a] - r[b] for r in rows]
    tmp = [{"sample": r["sample"], "ok": {"d": x}} for r, x in zip(rows, d)]
    return round(sum(d) / len(d), 4) if d else 0.0, V.cluster_ci(tmp, d, iters=iters, seed=17)


def load_baselines(items: list[dict]) -> dict:
    d = json.loads(E38.read_text(encoding="utf-8"))
    g_rows = {r["sample"]: r for r in d["d37n"]["G"]["rows"]}
    f_rows = {r["sample"]: r for r in d["d37n"]["F"]["rows"]}
    g = [g_rows[it["sample"]] for it in items]
    f = [f_rows[it["sample"]] for it in items]
    return {
        "G": round(sum(r["ok"]["M4-source-type"] for r in g) / len(g), 4),
        "F": round(sum(r["ok"]["M4-source-type"] for r in f) / len(f), 4),
        "M2": round(sum(r["ok"]["M2"] for r in g) / len(g), 4),
        "O": round(sum(r["ok"]["O"] for r in g) / len(g), 4),
        "G_rows": {r["sample"]: r["ok"]["M4-source-type"] for r in g},
        "F_rows": {r["sample"]: r["ok"]["M4-source-type"] for r in f},
        "M2_rows": {r["sample"]: r["ok"]["M2"] for r in g},
    }


def run(items: list[dict], tok, model, smoke: bool) -> dict:
    orders = [
        ("gold-first", lambda it: (it["gold_pos"], 1 - it["gold_pos"])),
        ("foil-first", lambda it: (1 - it["gold_pos"], it["gold_pos"])),
    ]
    rows: list[dict] = []
    for name, order_fn in orders:
        prompts = [selection_prompt(it, order_fn(it)) for it in items]
        t0 = time.perf_counter()
        sel_raw = generate(tok, model, prompts, max_new_tokens=8, bs=8)
        print(f"[select:{name}] {len(prompts)} prompts in {time.perf_counter()-t0:.1f}s", flush=True)

        answer_prompts = []
        selected = []
        for it, raw in zip(items, sel_raw):
            order = order_fn(it)
            choice = parse_choice(raw)
            valid = choice is not None
            sel_idx = order[choice] if valid else None
            selected.append((valid, sel_idx))
            answer_prompts.append(V.prompt(it, sel_idx))

        t0 = time.perf_counter()
        ans_raw = generate(tok, model, answer_prompts, max_new_tokens=32, bs=8)
        print(f"[answer:{name}] {len(answer_prompts)} prompts in {time.perf_counter()-t0:.1f}s", flush=True)

        for it, (valid, sel_idx), raw, pred in zip(items, selected, sel_raw, ans_raw):
            pred = V.clean(pred)
            rows.append({
                "sample": it["sample"],
                "q": it["q"],
                "gold": it["gold"],
                "direction": it["direction"],
                "order": name,
                "sel_raw": raw.strip(),
                "sel_valid": int(valid),
                "sel_idx": sel_idx,
                "sel_gold": int(sel_idx == it["gold_pos"]) if valid else 0,
                "pred": pred,
                "ok": int(D.robust_correct(pred, it["gold"])),
                "em": em_correct(pred, it["gold"]),
            })

    by_order = {}
    for name, _ in orders:
        sub = [r for r in rows if r["order"] == name]
        by_order[name] = summarize(sub)
    pooled = summarize(rows)

    # per-sample average over the two orders, for paired comparisons
    per_sample = {}
    for r in rows:
        per_sample.setdefault(r["sample"], []).append(r)
    nl = []
    for it in items:
        rs = per_sample[it["sample"]]
        nl.append({
            "sample": it["sample"],
            "ok": sum(x["ok"] for x in rs) / len(rs),
        })

    out = {
        "protocol": "D45_no_label_v1.0",
        "model": "Qwen2.5-1.5B-Instruct",
        "precision": "fp16",
        "bs": 8,
        "max_new_tokens_select": 8,
        "max_new_tokens_answer": 32,
        "n": len(items),
        "n_items": len(items),
        "n_rows": len(rows),
        "by_order": by_order,
        "pooled": pooled,
        "position_bias": round(by_order["gold-first"]["sel_acc"] - by_order["foil-first"]["sel_acc"], 4),
        "rows": rows,
    }
    if not smoke:
        base = load_baselines(items)
        for key in ("G", "F", "M2", "O"):
            out[f"baseline_{key}"] = base[key]
        for label, key in (("G", "G_rows"), ("F", "F_rows"), ("M2", "M2_rows")):
            b = base[key]
            paired = [{"sample": r["sample"], "ok": {"nl": r["ok"], "b": b[r["sample"]]}}
                      for r in nl]
            d = [r["ok"]["nl"] - r["ok"]["b"] for r in paired]
            out[f"delta_NL_vs_{label}"] = round(sum(d) / len(d), 4)
            out[f"ci_NL_vs_{label}"] = V.cluster_ci(
                [{"sample": r["sample"], "ok": {"d": x}} for r, x in zip(paired, d)],
                d, iters=10000, seed=17,
            )
        out["position_bias_flag"] = abs(out["position_bias"]) > 0.15
        if pooled["invalid"] > 0.05:
            verdict = "INADMISSIBLE_FORMAT"
        elif pooled["empty"] > 0.05:
            verdict = "INADMISSIBLE_EMPTY"
        elif len(items) < 40:
            verdict = "INADMISSIBLE_LOW_N"
        elif pooled["ans_acc"] >= 0.80 and pooled["sel_acc"] >= 0.80:
            verdict = "CONTENT_SUFFICIENT"
        elif pooled["ans_acc"] <= 0.65 or pooled["sel_acc"] <= 0.60:
            verdict = "CONTENT_INSUFFICIENT"
        else:
            verdict = "MIXED"
        out["verdict"] = verdict
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    items, audit = D.build_items()
    if a.smoke:
        items = items[:6]
    print(f"[data] n={len(items)} audit={audit['counts']}", flush=True)
    tok, model, path = load_model(str(MODEL) if MODEL.exists() else None)
    print(f"[model] {path}", flush=True)
    out = run(items, tok, model, a.smoke)
    out["audit"] = audit
    name = "e45_nolabel_smoke.json" if a.smoke else "e45_nolabel.json"
    (OUT / name).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {OUT / name}", flush=True)
    if not a.smoke:
        print(f"[verdict] {out['verdict']} pooled={out['pooled']} "
              f"deltas NL-M2={out['delta_NL_vs_M2']} NL-G={out['delta_NL_vs_G']} "
              f"NL-F={out['delta_NL_vs_F']}", flush=True)


if __name__ == "__main__":
    main()
