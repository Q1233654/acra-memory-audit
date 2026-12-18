"""D37N v1.1 + fixed-foil pi-sweep.

Modes:
  python p38_d37n_v11.py --mode d37n [--smoke]
  python p38_d37n_v11.py --mode pi   [--smoke]
  python p38_d37n_v11.py --mode both [--smoke]

D37N v1.1 fixes the v1.0 "new=gold" assumption by locating the answer-bearing
turn that actually contains the gold string. A = gold turn labeled document;
B = foil turn labeled document. The pi-sweep fixes the foil and varies the
probability that document is assigned to the gold turn.
"""
from __future__ import annotations

import argparse
import os
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import p8_locomo as P8
import p29_v50 as V
from acra.llm_mve import generate, load_model

DATA = Path("data/longmemeval_oracle.json")
OUT = Path("out")
_MODELS = Path(__file__).resolve().parent.parent / "models"
MODEL = Path(os.environ.get("ACRA_MODEL_1_5B", _MODELS / "Qwen2.5-1.5B-Instruct"))

NUM = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17",
    "eighteen": "18", "nineteen": "19", "twenty": "20", "thirty": "30",
    "forty": "40", "fifty": "50", "sixty": "60", "seventy": "70",
    "eighty": "80", "ninety": "90", "hundred": "100",
}

SYN = {
    "weekly": "every week",
    "daily": "every day",
    "monthly": "every month",
    "yearly": "every year",
    "annually": "every year",
}


def norm(s: str) -> str:
    s = (s or "").lower().replace("’", "'")
    s = re.sub(r"[^a-z0-9$%.':/ -]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    for w, d in NUM.items():
        s = re.sub(rf"\b{w}\b", d, s)
    for w, d in SYN.items():
        s = re.sub(rf"\b{w}\b", d, s)
    return s


def alts(gold: str) -> list[str]:
    g = str(gold)
    parts = [g]
    for pat in (r"\(or ([^)]+)\)", r"\(([^)]+)\)"):
        parts += re.findall(pat, g, flags=re.I)
    parts += re.split(r"\s*(?:;|/|\bor\b)\s*", g)
    out = []
    for p in parts:
        p = norm(p)
        p = re.sub(r"^(the|a|an)\s+", "", p).strip()
        if len(p) >= 2 or p.isdigit():
            out.append(p)
    return sorted(set(out), key=len, reverse=True)


def hit(text: str, gold: str) -> bool:
    t = " " + norm(text) + " "
    for a in alts(gold):
        if a.isdigit():
            if re.search(rf"(?<![\d/]){re.escape(a)}(?![\d/])", t):
                return True
        elif a in t:
            return True
    return False


def toks(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", norm(s))


def token_f1(pred: str, gold: str) -> float:
    p, g = toks(pred), toks(gold)
    if not p or not g:
        return 0.0
    common = Counter(p) & Counter(g)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(p)
    rec = overlap / len(g)
    return 2 * prec * rec / (prec + rec)


def robust_correct(pred: str, gold: str) -> bool:
    if hit(pred, gold):
        return True
    return token_f1(pred, gold) >= 0.60


def build_items() -> tuple[list[dict], dict]:
    data = json.loads(DATA.read_text(encoding="utf-8"))
    items: list[dict] = []
    audit = Counter()
    excluded: list[dict] = []
    for x in data:
        if x.get("question_type") != "knowledge-update":
            continue
        ans: list[tuple[int, str]] = []
        for si, sess in enumerate(x["haystack_sessions"]):
            for t in sess:
                if t.get("has_answer") and t.get("role") == "user":
                    ans.append((si, t.get("content", "")))
        if len(ans) < 2:
            audit["no_answer_turns"] += 1
            excluded.append({"qid": x["question_id"], "reason": "no_answer_turns"})
            continue
        gold = x.get("answer", "")
        if isinstance(gold, list):
            gold = "; ".join(str(g) for g in gold)
        gold = str(gold)
        hits = [i for i, (_, txt) in enumerate(ans) if hit(txt, gold)]
        if len(hits) != 1:
            audit["zero_hit" if not hits else "multi_hit"] += 1
            excluded.append({"qid": x["question_id"], "reason": "zero_hit" if not hits else "multi_hit",
                             "gold": gold, "n_hits": len(hits)})
            continue
        gi = hits[0]
        # nearest answer-bearing turn with different content
        order = [i for i in (gi + 1, gi - 1) if 0 <= i < len(ans)]
        fi = None
        for cand in order:
            if norm(ans[cand][1]) != norm(ans[gi][1]):
                fi = cand
                break
        if fi is None:
            audit["no_distinct_foil"] += 1
            excluded.append({"qid": x["question_id"], "reason": "no_distinct_foil"})
            continue
        gold_turn, foil_turn = ans[gi], ans[fi]
        if gi < fi:
            turns = [gold_turn, foil_turn]
            gold_pos = 0
        else:
            turns = [foil_turn, gold_turn]
            gold_pos = 1
        direction = "current" if gi > fi else "previous"
        items.append({
            "sample": x["question_id"],
            "q": str(x["question"]),
            "gold": gold,
            "turns": [
                {"text": turns[0][1], "speaker": "user", "sess": 0, "source": "user"},
                {"text": turns[1][1], "speaker": "user", "sess": 1, "source": "user"},
            ],
            "evidence": [gold_pos],
            "force_evidence": gold_pos,
            "anchor": {},
            "names": ["user"],
            "cat": "knowledge-update",
            "gold_pos": gold_pos,
            "direction": direction,
            "gold_session": gold_turn[0],
            "foil_session": foil_turn[0],
        })
        audit["ok"] += 1
    audit["total_knowledge_update"] = audit["ok"] + audit["zero_hit"] + audit["multi_hit"] + audit["no_answer_turns"] + audit["no_distinct_foil"]
    return items, {"counts": dict(audit), "excluded": excluded}


def set_cond(items: list[dict], cond: str) -> list[dict]:
    out = []
    for it in items:
        x = json.loads(json.dumps(it))
        g = x["gold_pos"]
        f = 1 - g
        if cond == "G":
            x["turns"][g]["source"] = "document"
            x["turns"][f]["source"] = "user"
        elif cond == "F":
            x["turns"][f]["source"] = "document"
            x["turns"][g]["source"] = "user"
        else:
            raise ValueError(cond)
        out.append(x)
    return out


def eval_arms_v11(items: list[dict], arms: list[str], tok, model, bs: int = 8,
                  max_new_tokens: int = 32) -> list[dict]:
    rows = [{"sample": it["sample"], "q": it["q"], "gold": it["gold"],
             "direction": it["direction"], "ok": {}, "p1": {}, "pred": {}, "idx": {}}
            for it in items]
    scores = [P8.bm25([t["text"] for t in it["turns"]], it["q"]) for it in items]
    for arm in arms:
        prompts = []
        for pos, (it, sc) in enumerate(zip(items, scores)):
            if arm == "B":
                rows[pos]["idx"][arm] = None
                prompts.append(V.prompt(it, None))
                continue
            if arm == "O":
                rows[pos]["idx"][arm] = it["evidence"][0] if it.get("evidence") else None
                prompts.append(V.prompt_o(it))
                continue
            idx, _ = V.rank_arm(it, sc, arm)
            rows[pos]["idx"][arm] = idx
            prompts.append(V.prompt(it, idx))
        t0 = time.perf_counter()
        raw = generate(tok, model, prompts, max_new_tokens=max_new_tokens, bs=bs)
        for r, it, pred in zip(rows, items, raw):
            pred = V.clean(pred)
            r["pred"][arm] = pred
            r["ok"][arm] = int(robust_correct(pred, it["gold"]))
            r["p1"][arm] = int(V.is_hit(it, r["idx"].get(arm)))
        print(f"  [{arm}] n={len(items)} acc={sum(x['ok'][arm] for x in rows)/len(rows):.4f} "
              f"time={time.perf_counter()-t0:.1f}s", flush=True)
    return rows


def arm_summary(rows: list[dict], arm: str) -> dict:
    n = len(rows)
    return {
        "acc": round(sum(r["ok"][arm] for r in rows) / n, 4) if n else 0.0,
        "p1": round(sum(r["p1"][arm] for r in rows) / n, 4) if n else 0.0,
        "empty": round(sum(1 for r in rows if not r["pred"][arm]) / n, 4) if n else 0.0,
        "n": n,
    }


def paired(rows: list[dict], a: str, b: str = "M2", iters: int = 10000) -> tuple[float, list[float]]:
    d = [r["ok"][a] - r["ok"][b] for r in rows]
    return round(sum(d) / len(d), 4) if d else 0.0, V.cluster_ci(rows, d, iters=iters, seed=17)


def evaluate_condition(items: list[dict], cond: str, tok, model, bs: int) -> dict:
    arms = ["B", "M2", "M4-source-type", "M4-recency", "O"]
    rows = eval_arms_v11(set_cond(items, cond), arms, tok, model, bs)
    out = {"n": len(rows), "arms": {a: arm_summary(rows, a) for a in arms}}
    for a in ("M4-source-type", "M4-recency"):
        d, ci = paired(rows, a, "M2")
        out[f"delta_{a}_vs_M2"] = d
        out[f"ci_{a}_vs_M2"] = ci
    d, ci = paired(rows, "M4-source-type", "M4-recency")
    out["delta_source_vs_recency"] = d
    out["ci_source_vs_recency"] = ci
    out["rows"] = rows
    return out


def verdict_d37n(g: dict, f: dict, n: int) -> tuple[str, list[str]]:
    reasons = []
    if n < 40:
        return "INADMISSIBLE_LOW_N", [f"n={n}<40"]
    for label, res in (("G", g), ("F", f)):
        if res["arms"]["B"]["acc"] > 0.35:
            reasons.append(f"{label}:B={res['arms']['B']['acc']:.3f}>0.35")
        if res["arms"]["O"]["acc"] < 0.90:
            reasons.append(f"{label}:O={res['arms']['O']['acc']:.3f}<0.90")
        if res["arms"]["M2"]["p1"] > 0.85:
            reasons.append(f"{label}:M2p1={res['arms']['M2']['p1']:.3f}>0.85")
    if reasons:
        return "INADMISSIBLE_TASK", reasons
    d = g["arms"]["M4-source-type"]["acc"] - f["arms"]["M4-source-type"]["acc"]
    ci = g.get("ci_source_vs_foil")
    if d >= 0.10 and ci and ci[0] > 0:
        return "LABEL_PRIOR", [f"A-B={d:.3f} CI={ci}"]
    if g["delta_M4-source-type_vs_M2"] > 0 and f["delta_M4-source-type_vs_M2"] < 0:
        return "ASYMMETRIC", [f"A-M2={g['delta_M4-source-type_vs_M2']:.3f}",
                              f"B-M2={f['delta_M4-source-type_vs_M2']:.3f}"]
    return "NULL", [f"A-B={d:.3f}"]


def d37n_main(items: list[dict], tok, model, bs: int) -> dict:
    print("[D37N v1.1] condition G (gold=document)", flush=True)
    g = evaluate_condition(items, "G", tok, model, bs)
    print("[D37N v1.1] condition F (foil=document)", flush=True)
    f = evaluate_condition(items, "F", tok, model, bs)
    # paired A-B by sample
    gmap = {r["sample"]: r for r in g["rows"]}
    d_ab = []
    for rf in f["rows"]:
        rg = gmap[rf["sample"]]
        d_ab.append(rg["ok"]["M4-source-type"] - rf["ok"]["M4-source-type"])
    # rows for cluster CI need sample
    tmp = [{"sample": rf["sample"], "ok": {"d": d}} for rf, d in zip(f["rows"], d_ab)]
    ci_ab = V.cluster_ci(tmp, [r["ok"]["d"] for r in tmp], iters=10000, seed=17)
    g["delta_source_vs_foil"] = round(sum(d_ab) / len(d_ab), 4) if d_ab else 0.0
    g["ci_source_vs_foil"] = ci_ab
    verdict, reasons = verdict_d37n(g, f, len(items))
    # stratified descriptives
    strat = {}
    for direction in ("current", "previous"):
        rws_g = [r for r in g["rows"] if r["direction"] == direction]
        rws_f = [r for r in f["rows"] if r["direction"] == direction]
        if not rws_g:
            continue
        strat[direction] = {
            "n": len(rws_g),
            "G_source": arm_summary(rws_g, "M4-source-type")["acc"],
            "G_M2": arm_summary(rws_g, "M2")["acc"],
            "G_O": arm_summary(rws_g, "O")["acc"],
            "F_source": arm_summary(rws_f, "M4-source-type")["acc"],
            "F_M2": arm_summary(rws_f, "M2")["acc"],
        }
    return {
        "protocol": "D37N_v1.1",
        "model": "1.5b",
        "n": len(items),
        "headroom": round(g["arms"]["O"]["acc"] - g["arms"]["M2"]["acc"], 4),
        "verdict": verdict,
        "reasons": reasons,
        "G": g,
        "F": f,
        "A_minus_B": g.get("delta_source_vs_foil"),
        "A_minus_B_ci": ci_ab,
        "stratified": strat,
    }


def _fit(xs: list[float], ys: list[float]) -> tuple[float, float, float | None]:
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    var = sum((x - mx) ** 2 for x in xs)
    if var == 0:
        return 0.0, my, None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var
    intercept = my - slope * mx
    pi_star = -intercept / slope if slope != 0 else None
    return slope, intercept, pi_star


def pi_main(items: list[dict], tok, model, bs: int, smoke: bool = False) -> dict:
    print("[pi-sweep] baselines B/M2/O", flush=True)
    base_rows = eval_arms_v11(items, ["B", "M2", "O"], tok, model, bs)
    base = {a: arm_summary(base_rows, a) for a in ("B", "M2", "O")}
    pi_levels = [0.0, 1.0] if smoke else [0.0, 0.25, 0.5, 0.75, 1.0]
    n_assign = 1 if smoke else 10
    per_pi: dict[float, list[list[dict]]] = {}
    for pi in pi_levels:
        n_gold = round(pi * len(items))
        assigns = 1 if pi in (0.0, 1.0) else n_assign
        per_pi[pi] = []
        for j in range(assigns):
            rng = random.Random(4300 + int(pi * 100) + j)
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
            rows = eval_arms_v11(work, ["M4-source-type"], tok, model, bs)
            for r, it in zip(rows, work):
                r["labeled_idx"] = next(i for i, t in enumerate(it["turns"]) if t.get("source") == "document")
                r["p1_labeled"] = int(r["idx"]["M4-source-type"] == r["labeled_idx"])
            per_pi[pi].append(rows)
            print(f"  pi={pi:.2f} assign={j} acc={sum(r['ok']['M4-source-type'] for r in rows)/len(rows):.4f} "
                  f"p1_labeled={sum(r['p1_labeled'] for r in rows)/len(rows):.4f}", flush=True)
    summary = {}
    for pi in pi_levels:
        allr = [r for rows in per_pi[pi] for r in rows]
        summary[str(pi)] = {
            "acc": round(sum(r["ok"]["M4-source-type"] for r in allr) / len(allr), 4),
            "p1_gold": round(sum(r["p1"]["M4-source-type"] for r in allr) / len(allr), 4),
            "p1_labeled": round(sum(r["p1_labeled"] for r in allr) / len(allr), 4),
            "n_assign": len(per_pi[pi]),
        }
    xs = [pi for pi in pi_levels]
    ys = [summary[str(pi)]["acc"] for pi in pi_levels]
    slope, intercept, pi_star = _fit(xs, ys)
    # item-cluster bootstrap of slope/pi*
    samples = [it["sample"] for it in items]
    rng = random.Random(17)
    boots = []
    for _ in range(2000 if smoke else 10000):
        pick = [rng.choice(samples) for _ in samples]
        cnt = Counter(pick)
        ys_b = []
        for pi in pi_levels:
            vals = []
            for rows in per_pi[pi]:
                for r in rows:
                    if r["sample"] in cnt:
                        vals.extend([r["ok"]["M4-source-type"]] * cnt[r["sample"]])
            ys_b.append(sum(vals) / len(vals) if vals else 0.0)
        s, a, p = _fit(xs, ys_b)
        boots.append((s, p))
    slopes = sorted(b[0] for b in boots)
    pis = sorted(b[1] for b in boots if b[1] is not None)
    ci_slope = [round(slopes[int(0.025 * len(slopes))], 4), round(slopes[int(0.975 * len(slopes)) - 1], 4)]
    ci_pi = [round(pis[int(0.025 * len(pis))], 4), round(pis[int(0.975 * len(pis)) - 1], 4)] if pis else None
    manip_ok = all(summary[str(pi)]["p1_labeled"] >= 0.95 for pi in pi_levels)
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
        "protocol": "D43_pi_sweep_v1.0",
        "model": "1.5b",
        "n": len(items),
        "base": base,
        "pi": summary,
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
    ap.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    items, audit = build_items()
    if a.n:
        items = items[: a.n]
    if a.smoke:
        items = items[:6]
    print(f"[data] n={len(items)} audit={audit['counts']}", flush=True)
    tok, model, path = load_model(str(MODEL) if MODEL.exists() else None)
    print(f"[model] {path}", flush=True)
    out = {"protocol": "D37N_v1.1 + D43_v1.0", "model": "1.5b",
           "n": len(items), "audit": audit, "path": str(path)}
    if a.mode in ("d37n", "both"):
        out["d37n"] = d37n_main(items, tok, model, 8)
    if a.mode in ("pi", "both"):
        out["pi"] = pi_main(items, tok, model, 8, smoke=a.smoke)
    name = "e38_d37n_v11_smoke.json" if a.smoke else "e38_d37n_v11_1.5b.json"
    (OUT / name).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {OUT / name}", flush=True)
    if "d37n" in out:
        print(f"[D37N] {out['d37n']['verdict']} n={out['d37n']['n']} "
              f"A-B={out['d37n']['A_minus_B']} CI={out['d37n']['A_minus_B_ci']}", flush=True)
    if "pi" in out:
        print(f"[pi] {out['pi']['verdict']} fit={out['pi']['fit']}", flush=True)


if __name__ == "__main__":
    main()
