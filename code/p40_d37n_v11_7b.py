"""D44: 7B (nf4 4bit) D37N v1.1 + D43.

Reuses the 1.5B item construction and robust scorer; only the model changes.
The pi fit is implemented here against Delta(pi)=acc_source(pi)-acc_M2
(the sealed 1.5B code's pi_main fit acc(pi), corrected separately).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

import p38_d37n_v11 as D
from p9b_m4m5_7b import load_4bit

OUT = Path("out")


def em_correct(pred: str, gold: str) -> int:
    p = D.norm(pred)
    return int(any(p == a for a in D.alts(gold)))


def add_em(rows: list[dict], items: list[dict]) -> None:
    for r, it in zip(rows, items):
        r["em"] = {arm: em_correct(r["pred"][arm], it["gold"]) for arm in r["ok"]}


def em_summary(rows: list[dict], arm: str) -> float:
    return round(sum(r["em"][arm] for r in rows) / len(rows), 4) if rows else 0.0


def d37n_7b(items: list[dict], tok, model) -> dict:
    res = D.d37n_main(items, tok, model, 1)
    for cond in ("G", "F"):
        add_em(res[cond]["rows"], items)
        res[cond]["em"] = {a: em_summary(res[cond]["rows"], a)
                           for a in res[cond]["arms"]}
    res["em_note"] = "normalized EM; primary is the robust scorer"
    return res


def pi_7b(items: list[dict], tok, model, smoke: bool = False) -> dict:
    print("[pi-7B] baselines B/M2/O", flush=True)
    base_rows = D.eval_arms_v11(items, ["B", "M2", "O"], tok, model, 1)
    base = {a: D.arm_summary(base_rows, a) for a in ("B", "M2", "O")}
    add_em(base_rows, items)
    base_em = {a: em_summary(base_rows, a) for a in ("B", "M2", "O")}
    levels = [0.0, 1.0] if smoke else [0.0, 0.25, 0.5, 0.75, 1.0]
    per_pi: dict[float, list[list[dict]]] = {}
    for pi in levels:
        n_gold = round(pi * len(items))
        assigns = 1 if pi in (0.0, 1.0) else (1 if smoke else 5)
        per_pi[pi] = []
        for j in range(assigns):
            rng = random.Random(4400 + int(pi * 100) + j)
            picks = list(range(len(items)))
            rng.shuffle(picks)
            gold_set = set(picks[:n_gold])
            work = []
            for k, it in enumerate(items):
                x = json.loads(json.dumps(it))
                g, f = x["gold_pos"], 1 - x["gold_pos"]
                x["turns"][g]["source"] = "document" if k in gold_set else "user"
                x["turns"][f]["source"] = "user" if k in gold_set else "document"
                work.append(x)
            rows = D.eval_arms_v11(work, ["M4-source-type"], tok, model, 1)
            add_em(rows, work)
            for r, it in zip(rows, work):
                r["labeled_idx"] = next(i for i, t in enumerate(it["turns"])
                                        if t.get("source") == "document")
                r["p1_labeled"] = int(r["idx"]["M4-source-type"] == r["labeled_idx"])
            per_pi[pi].append(rows)
            print(f"  pi={pi:.2f} assign={j} acc={sum(r['ok']['M4-source-type'] for r in rows)/len(rows):.4f} "
                  f"p1_labeled={sum(r['p1_labeled'] for r in rows)/len(rows):.4f}", flush=True)
    summary = {}
    for pi in levels:
        allr = [r for rows in per_pi[pi] for r in rows]
        summary[str(pi)] = {
            "acc": round(sum(r["ok"]["M4-source-type"] for r in allr) / len(allr), 4),
            "em": round(sum(r["em"]["M4-source-type"] for r in allr) / len(allr), 4),
            "p1_gold": round(sum(r["p1"]["M4-source-type"] for r in allr) / len(allr), 4),
            "p1_labeled": round(sum(r["p1_labeled"] for r in allr) / len(allr), 4),
            "n_assign": len(per_pi[pi]),
        }
    xs = levels
    ys_delta = [summary[str(p)]["acc"] - base["M2"]["acc"] for p in levels]
    slope, intercept, pi_star = D._fit(xs, ys_delta)
    samples = [it["sample"] for it in items]
    rng = random.Random(17)
    boots = []
    for _ in range(2000 if smoke else 10000):
        pick = [rng.choice(samples) for _ in samples]
        cnt = Counter(pick)
        ys_b = []
        for p in levels:
            vals = []
            for rows in per_pi[p]:
                for r in rows:
                    if r["sample"] in cnt:
                        vals.extend([r["ok"]["M4-source-type"]] * cnt[r["sample"]])
            ys_b.append((sum(vals) / len(vals) if vals else 0.0) - base["M2"]["acc"])
        s, a, ps = D._fit(xs, ys_b)
        boots.append((s, ps))
    ss = sorted(b[0] for b in boots)
    ps_ = sorted(b[1] for b in boots if b[1] is not None)
    ci_slope = [round(ss[int(.025 * len(ss))], 4), round(ss[int(.975 * len(ss)) - 1], 4)]
    ci_pi = [round(ps_[int(.025 * len(ps_))], 4), round(ps_[int(.975 * len(ps_)) - 1], 4)] if ps_ else None
    manip_ok = all(summary[str(p)]["p1_labeled"] >= 0.95 for p in levels)
    if not manip_ok:
        verdict = "INADMISSIBLE_MANIPULATION"
    elif base["B"]["acc"] > 0.35 or base["O"]["acc"] < 0.90 or base["M2"]["p1"] > 0.85:
        verdict = "INADMISSIBLE_TASK"
    elif slope > 0 and ci_slope[0] > 0 and pi_star is not None and 0 < pi_star < 1:
        verdict = "MONOTONE_PRIOR"
    elif slope > 0:
        verdict = "WEAK_MONOTONE"
    else:
        verdict = "NOT_MONOTONE"
    return {
        "base": base, "base_em": base_em, "pi": summary,
        "fit": {"slope": round(slope, 4), "intercept": round(intercept, 4),
                "pi_star": round(pi_star, 4) if pi_star is not None else None,
                "ci_slope": ci_slope, "ci_pi_star": ci_pi},
        "verdict": verdict,
        "assignments": {str(k): v for k, v in per_pi.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["d37n", "pi", "both"], default="both")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    items, audit = D.build_items()
    if a.smoke:
        items = items[:6]
    print(f"[data] n={len(items)} audit={audit['counts']}", flush=True)
    tok, model = load_4bit()
    print("[model] 7B nf4 4bit", flush=True)
    out = {"protocol": "D44_7B_D37N_D43_v1.0", "model": "Qwen2.5-7B-Instruct",
           "quant": "nf4-4bit", "bs": 1, "max_new_tokens": 32,
           "n": len(items), "audit": audit}
    if a.mode in ("d37n", "both"):
        t0 = time.time()
        out["d37n"] = d37n_7b(items, tok, model)
        print(f"[D37N-7B] {out['d37n']['verdict']} A-B={out['d37n']['A_minus_B']} "
              f"CI={out['d37n']['A_minus_B_ci']} ({time.time()-t0:.0f}s)", flush=True)
    if a.mode in ("pi", "both"):
        t0 = time.time()
        out["pi"] = pi_7b(items, tok, model, smoke=a.smoke)
        print(f"[pi-7B] {out['pi']['verdict']} fit={out['pi']['fit']} ({time.time()-t0:.0f}s)", flush=True)
    name = "e40_d37n_v11_7b_smoke.json" if a.smoke else "e40_d37n_v11_7b.json"
    (OUT / name).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {OUT / name}", flush=True)


if __name__ == "__main__":
    main()
