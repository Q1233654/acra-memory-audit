"""D5 v1.1：7B（4bit）规模复现。协议见 ACRA_预注册_D5_v1.1_Amendment1.md。

用法：
    python p9b_m4m5_7b.py --smoke   # 6 条管线验证
    python p9b_m4m5_7b.py           # n=200
"""
from __future__ import annotations

import argparse
import os
import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import p9_m4m5 as P9
import p8_locomo as P8

_MODELS = Path(__file__).resolve().parent.parent / "models"
MODEL = Path(os.environ.get("ACRA_MODEL_7B", _MODELS / "Qwen2.5-7B-Instruct"))
MODEL_ID = str(MODEL) if MODEL.exists() else "Qwen/Qwen2.5-7B-Instruct"
OUT = Path("out")
N = 200
TOPK = 2


def load_4bit():
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tok = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, quantization_config=bnb, device_map="cuda:0",
        trust_remote_code=True, use_kernels=False,
    )
    model.eval()
    return tok, model


def gen(tok, model, prompts, bs=4, max_new_tokens=16):
    outs = []
    for i in range(0, len(prompts), bs):
        chunk = prompts[i:i + bs]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=2048)
        enc = {k: v.to("cuda:0") for k, v in enc.items()}
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                               pad_token_id=tok.pad_token_id)
        new = g[:, enc["input_ids"].shape[1]:]
        outs.extend(tok.batch_decode(new, skip_special_tokens=True))
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    items = P9.load_items()
    rng = random.Random(1000)
    items = items[:6] if a.smoke else rng.sample(items, N)
    tok, model = load_4bit()
    print(f"[model] 7B-4bit items={len(items)}", flush=True)

    docs = [[t["text"] for t in it["turns"]] for it in items]
    m5_raw = gen(tok, model, [P9.M5_PROMPT.format(q=it["q"]) for it in items], 4, 48)
    chosen, n_parsed = [], 0
    for it, raw, d in zip(items, m5_raw, docs):
        extra = P9.parse_queries(raw, it["q"])
        n_parsed += int(len(extra) > 0)
        chosen.append(P9.choose_query(it, [it["q"]] + extra, d))
    print(f"[M5] parsed={n_parsed}/{len(items)}", flush=True)

    ranks = {"B": [], "M4": [], "M5": [], "M45": []}
    for it, d, q5 in zip(items, docs, chosen):
        s0 = P8.bm25(d, it["q"])
        s5 = P8.bm25(d, q5)
        ranks["B"].append(P9.topk(s0))
        ranks["M4"].append(P9.rerank(it, s0))
        ranks["M5"].append(P9.topk(s5))
        ranks["M45"].append(P9.rerank(it, s5))

    prompts = {k: [P9.build_prompt(it, ranks[k][i]) for i, it in enumerate(items)] for k in ranks}
    outs = {k: gen(tok, model, prompts[k], 4, 16) for k in ranks}

    rows = []
    ps = {"B": [], "M4": [], "M5": [], "M45": []}
    for i, it in enumerate(items):
        ev = set(it["evidence"])
        r = {"i": i, "sample": it["sample"], "cat": it["cat"]}
        for k in ranks:
            r["acc_" + k] = int(P8.correct(outs[k][i], it["gold"]))
            r["p_" + k] = int(any(j in ev for j in ranks[k][i]))
            ps[k].append(r["p_" + k])
        rows.append(r)

    if a.smoke:
        print("smoke ok:", {k: round(sum(r["acc_" + k] for r in rows) / len(rows), 3) for k in ranks})
        return

    res = {}
    for k in ranks:
        acc = [r["acc_" + k] for r in rows]
        res[k] = {"acc": round(sum(acc) / len(acc), 4), "p": round(sum(ps[k]) / len(ps[k]), 4),
                  "acc_ci": P9.boot_ci(acc), "n": len(rows)}

    diffs = {}
    for k in ("M4", "M5", "M45"):
        d = [r["acc_" + k] - r["acc_B"] for r in rows]
        diffs[k] = {"d_acc": round(sum(d) / len(d), 4), "ci": P9.boot_ci(d),
                    "d_p": round(sum(r["p_" + k] - r["p_B"] for r in rows) / len(rows), 4)}

    ic = [(r["acc_M45"] - r["acc_M5"]) - (r["acc_M4"] - r["acc_B"]) for r in rows]
    synergy = [r["acc_M45"] - max(r["acc_M4"], r["acc_M5"]) for r in rows]
    res["interaction"] = {"ic": round(sum(ic) / len(ic), 4), "ci": P9.boot_ci(ic)}
    res["synergy_vs_best_single"] = {"d": round(sum(synergy) / len(synergy), 4), "ci": P9.boot_ci(synergy)}
    res["M5_parse_rate"] = round(n_parsed / len(items), 4)

    out = {"exp": "D5b/7B", "benchmark": "LoCoMo", "n": len(items), "top_k": TOPK,
           "model": MODEL_ID + " (nf4 4bit)", "results": res, "diffs": diffs, "rows": rows,
           "note": "7B 4bit 规模复现；bs=4"}
    OUT.mkdir(exist_ok=True)
    (OUT / "p9b_m4m5_7b.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
