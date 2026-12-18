"""Cluster bootstrap for the 7B replication."""
from __future__ import annotations

import json
import random
from pathlib import Path

OUT = Path("out")
ITERS = 5000
SEED = 17


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def boot(rows, a, b):
    by = {}
    for r in rows:
        by.setdefault(r["sample"], []).append(r)
    samples = list(by)
    rng = random.Random(SEED)
    vals = []
    for _ in range(ITERS):
        pick = [rng.choice(samples) for _ in samples]
        rs = [r for s in pick for r in by[s]]
        vals.append(mean([r["ok"][a] for r in rs]) - mean([r["ok"][b] for r in rs]))
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals)) - 1], 4)]


def acc(rows, a):
    return round(mean([r["ok"][a] for r in rows]), 4)


def main():
    p = OUT / "e34_narrow_7b.json"
    j = json.loads(p.read_text(encoding="utf-8"))
    out = {}
    for exp, arms in (("D37R", ("M2", "M4-source-type")), ("D42", ("M2", "M4-source-type", "M4-content"))):
        rows = j[exp]["rows"]
        d = {"n": len(rows)}
        for a in arms:
            d[a] = acc(rows, a)
        d["delta_source"] = round(acc(rows, "M4-source-type") - acc(rows, "M2"), 4)
        d["ci_source"] = boot(rows, "M4-source-type", "M2")
        if exp == "D42":
            d["delta_content"] = round(acc(rows, "M4-content") - acc(rows, "M2"), 4)
            d["ci_content"] = boot(rows, "M4-content", "M2")
            d["gap"] = round(acc(rows, "M4-source-type") - acc(rows, "M4-content"), 4)
            d["ci_gap"] = boot(rows, "M4-source-type", "M4-content")
        out[exp] = d
    (OUT / "e35_narrow_analysis_7b.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
