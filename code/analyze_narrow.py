"""Post-hoc cluster bootstrap for the narrow-paper results.

Reads existing run files; does not run the model or change any verdict.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

OUT = Path("out")
ITERS = 5000
SEED = 17


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def cluster_boot(rows, a, b, iters=ITERS, seed=SEED):
    by = {}
    for r in rows:
        by.setdefault(r["sample"], []).append(r)
    samples = list(by)
    rng = random.Random(seed)
    vals = []
    for _ in range(iters):
        pick = [rng.choice(samples) for _ in samples]
        rs = [r for s in pick for r in by[s]]
        vals.append(mean([r["ok"][a] for r in rs]) - mean([r["ok"][b] for r in rs]))
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals)) - 1], 4)]


def arm_acc(rows, a):
    return round(mean([r["ok"][a] for r in rows]), 4)


def main():
    p35 = json.loads((OUT / "e33_v60_1.5b.json").read_text(encoding="utf-8"))
    p34 = json.loads((OUT / "e34_narrow_1.5b.json").read_text(encoding="utf-8"))

    out = {}

    for cond in ("A", "B", "C"):
        rows = p35["D35"]["conditions"][cond]["rows"]
        out[f"D35_{cond}"] = {
            "n": len(rows),
            "M2": arm_acc(rows, "M2"),
            "M4-source-type": arm_acc(rows, "M4-source-type"),
            "delta": round(arm_acc(rows, "M4-source-type") - arm_acc(rows, "M2"), 4),
            "ci": cluster_boot(rows, "M4-source-type", "M2"),
        }

    rows = p35["D36"]["rows"]
    out["D36"] = {
        "n": len(rows),
        "M2": arm_acc(rows, "M2"),
        "M4-source-type": arm_acc(rows, "M4-source-type"),
        "delta": round(arm_acc(rows, "M4-source-type") - arm_acc(rows, "M2"), 4),
        "ci": cluster_boot(rows, "M4-source-type", "M2"),
    }

    for exp in ("D37R", "D42"):
        rows = p34[exp]["rows"]
        out[exp] = {
            "n": len(rows),
            "M2": arm_acc(rows, "M2"),
            "M4-source-type": arm_acc(rows, "M4-source-type"),
            "delta_source": round(arm_acc(rows, "M4-source-type") - arm_acc(rows, "M2"), 4),
            "ci_source": cluster_boot(rows, "M4-source-type", "M2"),
        }
        if exp == "D42":
            out[exp]["M4-content"] = arm_acc(rows, "M4-content")
            out[exp]["delta_content"] = round(arm_acc(rows, "M4-content") - arm_acc(rows, "M2"), 4)
            out[exp]["ci_content"] = cluster_boot(rows, "M4-content", "M2")
            out[exp]["gap"] = round(arm_acc(rows, "M4-source-type") - arm_acc(rows, "M4-content"), 4)
            out[exp]["ci_gap"] = cluster_boot(rows, "M4-source-type", "M4-content")

    (OUT / "e35_narrow_analysis.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
