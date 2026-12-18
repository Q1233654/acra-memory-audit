"""Correct D43 fit: protocol primary endpoint is Delta(pi)=acc_source(pi)-acc_M2.

Reads the sealed run JSON; no model, no new data, no protocol/code changes.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

JSON = Path("out/e38_d37n_v11_1.5b.json")
OUT = Path("out/e39_pi_sweep_delta_analysis.json")


def fit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    var = sum((x - mx) ** 2 for x in xs)
    if var == 0:
        return 0.0, my, None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / var
    a = my - b * mx
    return b, a, (-a / b if b else None)


def main() -> None:
    data = json.loads(JSON.read_text(encoding="utf-8"))
    pi = data["pi"]
    base_m2 = pi["base"]["M2"]["acc"]
    levels = [float(k) for k in pi["assignments"]]
    levels.sort()
    per = {p: pi["assignments"][str(p)] for p in levels}
    rows = {}
    for p in levels:
        rows[p] = [r for assignment in per[p] for r in assignment]
    acc = {p: sum(r["ok"]["M4-source-type"] for r in rows[p]) / len(rows[p]) for p in levels}
    delta = {p: acc[p] - base_m2 for p in levels}
    b_d, a_d, pi_d = fit(levels, [delta[p] for p in levels])
    b_a, a_a, pi_a = fit(levels, [acc[p] for p in levels])

    samples = sorted({r["sample"] for r in rows[levels[0]]})
    rng = random.Random(17)
    boots = []
    for _ in range(10000):
        pick = [rng.choice(samples) for _ in samples]
        cnt = Counter(pick)
        ys = []
        for p in levels:
            vals = []
            for r in rows[p]:
                if r["sample"] in cnt:
                    vals.extend([r["ok"]["M4-source-type"]] * cnt[r["sample"]])
            ys.append(sum(vals) / len(vals) - base_m2 if vals else -base_m2)
        bs, aa, ps = fit(levels, ys)
        boots.append((bs, ps))
    slopes = sorted(x[0] for x in boots)
    pis = sorted(x[1] for x in boots if x[1] is not None)
    ci_slope = [round(slopes[int(.025 * len(slopes))], 4), round(slopes[int(.975 * len(slopes)) - 1], 4)]
    ci_pi = [round(pis[int(.025 * len(pis))], 4), round(pis[int(.975 * len(pis)) - 1], 4)] if pis else None

    if b_d > 0 and ci_slope[0] > 0 and pi_d is not None and 0 < pi_d < 1:
        verdict = "MONOTONE_PRIOR"
    elif b_d > 0:
        verdict = "WEAK_MONOTONE"
    else:
        verdict = "NOT_MONOTONE"

    out = {
        "source": str(JSON),
        "protocol": "D43_pi_sweep_v1.0",
        "note": "Corrected per protocol: fit Delta(pi)=acc_source(pi)-acc_M2, not acc(pi).",
        "n": data["n"],
        "base_M2": base_m2,
        "pi": {str(p): {"acc": round(acc[p], 4), "delta": round(delta[p], 4), "n_rows": len(rows[p])} for p in levels},
        "fit_delta": {"slope": round(b_d, 4), "intercept": round(a_d, 4),
                      "pi_star": round(pi_d, 4) if pi_d is not None else None,
                      "ci_slope": ci_slope, "ci_pi_star": ci_pi},
        "fit_acc_for_comparison": {"slope": round(b_a, 4), "intercept": round(a_a, 4),
                                   "pi_star": round(pi_a, 4) if pi_a is not None else None},
        "verdict": verdict,
    }
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out["pi"], indent=2, ensure_ascii=False))
    print(json.dumps({k: out[k] for k in ("base_M2", "fit_delta", "fit_acc_for_comparison", "verdict")},
                     indent=2, ensure_ascii=False))
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
