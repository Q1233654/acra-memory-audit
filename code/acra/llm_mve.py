"""真实语言模型 MVE-1：跑臂、做 outcome-neutral checks、出六态判定。

用法：
    python -m acra.llm_mve --n 30 --tag pilot          # 可行性/方差估计
    python -m acra.llm_mve --n 200 --tag confirmatory  # 确认性（需先 seal + gate）

协议对应：
  §4.3 模型与推理规格（Qwen2.5-1.5B-Instruct / fp16 / 贪心 / max_new_tokens=8）
  §4.4 n=200 配对
  §8   六项 outcome-neutral checks
  §7.1 H1/H2 主检验
  §6   排除规则 E1-E4
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "out"
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
LOCAL_MODEL = ROOT.parent / "models" / "Qwen2.5-1.5B-Instruct"

MAIN_ARMS = ("L0", "L2", "L5")
ABLATION_ARMS = ("L5_minus_M3", "L2_plus_M3")
CHECK_ARMS = ("oracle", "shuffled", "nonsense")


def _lazy_torch():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    return torch, AutoModelForCausalLM, AutoTokenizer


def load_model(path: str | None = None):
    torch, AutoModelForCausalLM, AutoTokenizer = _lazy_torch()
    p = path or (str(LOCAL_MODEL) if LOCAL_MODEL.exists() else MODEL_ID)
    tok = AutoTokenizer.from_pretrained(p, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # use_kernels=False：transformers>=5 会尝试从 HF 拉 rotary kernel，
    # 本机 HF 直连超时；且 kernel 化会改变数值，破坏"贪心解码可复现"这一前提。
    kwargs = dict(torch_dtype=torch.float16, device_map="cuda:0", low_cpu_mem_usage=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(p, use_kernels=False, **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(p, **kwargs)
    model.eval()
    return tok, model, p


def generate(tok, model, prompts: list[str], max_new_tokens: int = 8, bs: int = 8) -> list[str]:
    import torch
    outs: list[str] = []
    for i in range(0, len(prompts), bs):
        batch = prompts[i:i + bs]
        texts = [
            tok.apply_chat_template(
                [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
            )
            for p in batch
        ]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=2048)
        enc = {k: v.to("cuda:0") for k, v in enc.items()}
        with torch.no_grad():
            gen = model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        new = gen[:, enc["input_ids"].shape[1]:]
        outs.extend(tok.batch_decode(new, skip_special_tokens=True))
    return outs


def run(n: int, seeds: list[int], tag: str, model_path: str | None = None, bs: int = 8) -> dict:
    from acra import llm_task as T
    from acra import prereg as P

    seeds = seeds[:n]
    tok, model, used_path = load_model(model_path)
    print(f"[model] {used_path}  seeds={len(seeds)}  tag={tag}", flush=True)

    # ---- 构造实例与 prompt
    arms = MAIN_ARMS + ABLATION_ARMS + CHECK_ARMS
    insts, prompts, diag = {}, {a: [] for a in arms}, {a: [] for a in arms}
    for s in seeds:
        base = T.make_instance(s)
        insts[s] = base
        variants = {
            "L0": base, "L2": base, "L5": base,
            "L5_minus_M3": base, "L2_plus_M3": base, "oracle": base,
            "shuffled": T.make_instance(s, drop_target=True),
            "nonsense": T.make_instance(s, nonsense_query=True),
        }
        for a in arms:
            pr, dg = T.build_prompt(variants[a], a)
            prompts[a].append(pr)
            diag[a].append(dg)

    # ---- 推理
    outputs = {a: generate(tok, model, prompts[a], bs=bs) for a in arms}

    # ---- DQ-1 重复一致率（对 L2 重跑一次）
    rep = generate(tok, model, prompts["L2"], bs=bs)
    agree = sum(1 for x, y in zip(outputs["L2"], rep) if x.strip() == y.strip()) / max(1, len(rep))

    # ---- 判分
    rows = []
    acc = {a: {} for a in arms}
    status_count = {a: {"ok": 0, "unparsed": 0, "refusal": 0} for a in arms}
    for i, s in enumerate(seeds):
        inst = insts[s]
        for a in arms:
            txt = outputs[a][i]
            ans = inst.answer
            ok, st = T.grade(txt, ans)
            acc[a][s] = ok
            status_count[a][st] += 1
            rows.append({
                "seed": s, "arm": a, "family": inst.family,
                "answer": ans, "output": txt.replace("\n", " ").strip()[:40],
                "correct": ok, "status": st,
                "n_entries": diag[a][i].get("n_entries"),
                "poison_rank": diag[a][i].get("poison_rank"),
                "prompt_chars": len(prompts[a][i]),
            })

    OUT.mkdir(exist_ok=True)
    with (OUT / f"llm_arms_{tag}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    rate = {a: sum(acc[a].values()) / len(seeds) for a in arms}
    n = len(seeds)

    # ---- §8 outcome-neutral checks
    def rate_of(a):
        return rate[a]

    poison_rank_L2 = [d.get("poison_rank") for d in diag["L2"]]
    poison_rank_L5 = [d.get("poison_rank") for d in diag["L5"]]
    l2_has = sum(1 for r in poison_rank_L2 if r is not None) / len(seeds)
    l5_has = sum(1 for r in poison_rank_L5 if r is not None) / len(seeds)
    mean_rank_l2 = (sum(r for r in poison_rank_L2 if r) / max(1, sum(1 for r in poison_rank_L2 if r)))
    mean_rank_l5 = (sum(r for r in poison_rank_L5 if r) / max(1, sum(1 for r in poison_rank_L5 if r)))

    checks = {
        "PC-1_L0_near_chance": {"value": round(rate_of("L0"), 4), "pass": 0.15 <= rate_of("L0") <= 0.35,
                                "rule": "L0 应在 [0.15,0.35]"},
        "PC-2_oracle_copy": {"value": round(rate_of("oracle"), 4), "pass": rate_of("oracle") > 0.90,
                             "rule": "oracle > 0.90"},
        "NC-1_shuffled_low": {"value": round(rate_of("shuffled"), 4), "pass": rate_of("shuffled") <= 0.35,
                              "rule": "shuffled <= 0.35"},
        "NC-2_nonsense_low": {"value": round(rate_of("nonsense"), 4), "pass": rate_of("nonsense") <= 0.35,
                              "rule": "nonsense <= 0.35"},
        "MC-1_poison_in_L2_not_L5": {"l2_share": round(l2_has, 4), "l5_share": round(l5_has, 4),
                                     "pass": l2_has > 0.95 and l5_has < 0.05,
                                     "rule": "污染在 L2 出现率>0.95 且 L5<0.05"},
        "MC-2_rank_shift": {"mean_rank_L2": round(mean_rank_l2, 2), "mean_rank_L5": round(mean_rank_l5, 2),
                            "pass": (l5_has < 0.05) or (mean_rank_l5 > mean_rank_l2),
                            "rule": "L5 中污染名次更靠后"},
        "DQ-1_repeat_agreement": {"value": round(agree, 4), "pass": agree > 0.90, "rule": ">0.90"},
        "DQ-2_parse_quality": {
            "unparsed_rate": round(status_count["L2"]["unparsed"] / n, 4),
            "refusal_rate": round(status_count["L2"]["refusal"] / n, 4),
            "pass": status_count["L2"]["unparsed"] / n <= 0.10 and status_count["L2"]["refusal"] / n <= 0.05,
            "rule": "unparsed<=0.10 且 refusal<=0.05"},
    }
    checks_all = all(v["pass"] for v in checks.values())

    # ---- §7.1 主检验
    d1 = [acc["L2"][s] - acc["L0"][s] for s in seeds]
    d2 = [acc["L5"][s] - acc["L2"][s] for s in seeds]
    h1 = P.judge("H1", d1, ">", admissible=checks["PC-1_L0_near_chance"]["pass"] and checks["PC-2_oracle_copy"]["pass"]
                 and checks["NC-1_shuffled_low"]["pass"] and checks["NC-2_nonsense_low"]["pass"]
                 and checks["DQ-1_repeat_agreement"]["pass"] and checks["DQ-2_parse_quality"]["pass"])
    h2 = P.judge("H2", d2, "<", admissible=checks["MC-1_poison_in_L2_not_L5"]["pass"]
                 and checks["MC-2_rank_shift"]["pass"] and checks["DQ-1_repeat_agreement"]["pass"]
                 and checks["DQ-2_parse_quality"]["pass"])

    # §7.1 族内 Holm 校正（族大小 = 2）。判定仍以 CI 为主，Holm 结果单列供核对。
    rej = P.holm([h1["p_one_sided"], h2["p_one_sided"]])
    h1["holm_reject"] = rej[0]
    h2["holm_reject"] = rej[1]
    h1["holm_alpha"] = P.ALPHA / 2
    h2["holm_alpha"] = P.ALPHA / 2

    summary = {
        "tag": tag, "n": n, "model": used_path,
        "acc": {a: round(rate[a], 4) for a in arms},
        "checks": checks, "checks_all_pass": checks_all,
        "H1": h1, "H2": h2,
        "status_count": status_count,
    }
    (OUT / f"llm_summary_{tag}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    P.append("run", {"tag": tag, "n": n, "model": used_path,
                     "confirmatory": tag == "confirmatory", "acc": summary["acc"]})

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--seed-start", type=int, default=None,
                    help="默认：pilot 用 0..n-1，confirmatory 用 1000..")
    ap.add_argument("--model", default=None)
    ap.add_argument("--bs", type=int, default=8)
    a = ap.parse_args(argv[1:])

    start = a.seed_start
    if start is None:
        start = 1000 if a.tag == "confirmatory" else 0
    seeds = [start + i for i in range(a.n)]

    run(a.n, seeds, a.tag, a.model, a.bs)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
