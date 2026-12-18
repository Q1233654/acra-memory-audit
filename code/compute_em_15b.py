"""Compute normalized EM for the 1.5B D37N v1.1 rows."""
from __future__ import annotations

import json
from pathlib import Path

import p38_d37n_v11 as D

J = Path("out/e38_d37n_v11_1.5b.json")


def em(pred: str, gold: str) -> int:
    p = D.norm(pred)
    return int(any(p == a for a in D.alts(gold)))


def main() -> None:
    d = json.loads(J.read_text(encoding="utf-8"))
    for cond in ("G", "F"):
        rows = d["d37n"][cond]["rows"]
        out = {}
        for arm in ("M2", "M4-source-type", "M4-recency", "O"):
            out[arm] = round(sum(em(r["pred"][arm], r["gold"]) for r in rows) / len(rows), 4)
        print(cond, out, "n", len(rows))


if __name__ == "__main__":
    main()
