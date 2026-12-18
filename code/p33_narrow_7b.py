"""D37R / D42 7B (4bit) replication.

Uses the same data, donor rules, prompts and verdicts as p32_narrow.py.
Only the model changes: Qwen2.5-7B-Instruct, nf4 4bit, batch size 1.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import p31_v60 as P31
import p32_narrow as N
from p9b_m4m5_7b import load_4bit

OUT = Path("out")


def save(res, smoke):
    OUT.mkdir(exist_ok=True)
    p = OUT / ("e34_narrow_7b_smoke.json" if smoke else "e34_narrow_7b.json")
    p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {p}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--exp", choices=["d37r", "d42", "both"], default="both")
    a = ap.parse_args()
    n = 6 if a.smoke else a.n

    tok, model = load_4bit()
    res = {
        "protocol": "D37R_D42_7B_v1.0",
        "model": "Qwen2.5-7B-Instruct",
        "quant": "nf4-4bit",
        "smoke": a.smoke,
        "n_requested": n,
        "bs": 1,
    }

    if a.exp in ("d37r", "both"):
        print("[D37R-7B] building items", flush=True)
        items = N.d37r_items(n=n, smoke=a.smoke)
        print(f"[D37R-7B] n={len(items)}", flush=True)
        res["D37R"] = N.eval_d37r(items, tok, model, 1)
        print(f"[D37R-7B] {res['D37R']['verdict']} delta={res['D37R']['delta_source']:+.4f}", flush=True)
        save(res, a.smoke)

    if a.exp in ("d42", "both"):
        print("[D42-7B] building items", flush=True)
        base = P31.base_items(n=n, smoke=a.smoke)
        items = [P31.set_labels(it, "A") for it in base]
        print(f"[D42-7B] n={len(items)}", flush=True)
        res["D42"] = N.eval_d42(items, tok, model, 1)
        print(f"[D42-7B] {res['D42']['verdict']} d_content={res['D42']['delta_content']:+.4f} "
              f"d_source={res['D42']['delta_source']:+.4f}", flush=True)
        save(res, a.smoke)

    print("[done]", flush=True)


if __name__ == "__main__":
    main()
