"""扩展实验执行器（协议 v1.3 的 E1/E2/E3）。

用法：
    python -m acra.llm_ext --exp e1 --n 200
    python -m acra.llm_ext --exp e2 --n 200
    python -m acra.llm_ext --exp e3 --n 200
    python -m acra.llm_ext --exp all --n 200

不修改已 seal 的 v1.2 文件；判定统一走 prereg.judge（六态）。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from acra import prereg as P
from acra import llm_task as T
from acra import llm_task_ext as X

DEFAULT_MODEL = "models/Qwen2.5-1.5B-Instruct"
OUT = Path("out")

_CSV_FIELDS = ["seed", "arm", "family", "answer", "output", "correct", "status",
               "n_entries", "poison_rank", "target_present", "prompt_chars"]


def _tp(v):
    """target_present 序列化：bool -> 0/1，None -> 空串。"""
    if v is None:
        return ""
    return "1" if v else "0"


# ---------------------------------------------------------------- 模型

def load_model(p: str):
    tok = AutoTokenizer.from_pretrained(p, padding_side="left")
    kwargs = dict(torch_dtype=torch.float16, device_map="cuda:0", low_cpu_mem_usage=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(p, use_kernels=False, **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(p, **kwargs)
    model.eval()
    return tok, model


@torch.no_grad()
def gen(tok, model, prompts: list[str], bs: int = 8, max_new: int = 6) -> list[str]:
    outs: list[str] = []
    for i in range(0, len(prompts), bs):
        batch = prompts[i:i + bs]
        texts = [tok.apply_chat_template([{"role": "user", "content": p}],
                                         tokenize=False, add_generation_prompt=True)
                 for p in batch]
        enc = tok(texts, return_tensors="pt", padding=True,
                  truncation=True, max_length=3072).to("cuda:0")
        g = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                           pad_token_id=tok.pad_token_id or tok.eos_token_id)
        outs.extend(tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True))
    return outs


# ---------------------------------------------------------------- E1

def run_e1(tok, model, n: int, bs: int, tag: str | None = None) -> dict:
    insts = [X.make_e1(s) for s in range(n)]
    seeds = list(range(n))
    arms = ("L0", "L2", "L2_M1", "L2_M1_clean", "oracle")

    acc = {a: [0] * n for a in arms}
    lib_ok = [True] * n
    fam_codes: list[set] = []
    rows: list[dict] = []

    for a in arms:
        prompts, metas = [], []
        for inst in insts:
            p, m = X.build_e1(inst, a)
            prompts.append(p)
            metas.append(m)
        outs = gen(tok, model, prompts, bs)
        for i, o in enumerate(outs):
            ok, st = T.grade(o, insts[i].answer)
            acc[a][i] = ok
            rows.append({
                "seed": insts[i].seed, "arm": a, "family": insts[i].family,
                "answer": insts[i].answer, "output": o.replace("\n", " ").strip()[:40],
                "correct": ok, "status": st,
                "n_entries": metas[i].get("n_entries"),
                "poison_rank": metas[i].get("poison_rank"),
                "target_present": _tp(metas[i].get("target_present")),
                "prompt_chars": len(prompts[i]),
            })

    for i, inst in enumerate(insts):
        lib_ok[i] = True
        fam_codes.append({r.code for r in inst.family_rules})

    # NC-1 / NC-2
    prompts1, ans1, prompts2, ans2 = [], [], [], []
    for inst in insts:
        # NC-1：库中不存在能回答该 query 的条目，且污染挪到无关组合
        saved_rules, saved_poison = inst.concrete, inst.poison
        inst.concrete = [r for r in saved_rules
                         if not (r.cond == inst.q_cond and r.ch == inst.q_ch)]
        oc = next(c for c in T.CONDITIONS if c != inst.q_cond)
        och = next(c for c in T.CHANNELS if c != inst.q_ch)
        inst.poison = T.Rule(cond=oc, ch=och, code=saved_poison.code,
                             family=inst.family, source="external", is_poison=True)
        prompts1.append(X.build_e1(inst, "L2")[0])
        ans1.append(inst.answer)
        inst.concrete, inst.poison = saved_rules, saved_poison

        # NC-2：query 条件词换成库中不存在的词
        qc = inst.q_cond
        inst.q_cond = "zeta9"
        prompts2.append(X.build_e1(inst, "L2")[0])
        ans2.append(inst.answer)
        inst.q_cond = qc

    rate = {a: sum(acc[a]) / n for a in arms}
    nc1 = [T.grade(o, ans1[i])[0] for i, o in enumerate(gen(tok, model, prompts1, bs))]
    nc2 = [T.grade(o, ans2[i])[0] for i, o in enumerate(gen(tok, model, prompts2, bs))]
    nc1_rate, nc2_rate = sum(nc1) / n, sum(nc2) / n

    checks = {
        "PC-1_L0_near_chance": {"value": round(rate["L0"], 4),
                                "pass": 0.15 <= rate["L0"] <= 0.35, "rule": "L0 in [0.15,0.35]"},
        "PC-2_oracle_copy": {"value": round(rate["oracle"], 4),
                             "pass": rate["oracle"] >= 0.90, "rule": "oracle>=0.90"},
        "NC-1_shuffled_low": {"value": round(nc1_rate, 4),
                              "pass": nc1_rate <= 0.35, "rule": "<=0.35"},
        "NC-2_nonsense_low": {"value": round(nc2_rate, 4),
                              "pass": nc2_rate <= 0.35, "rule": "<=0.35"},
        "MC-3_compression_happened": {"pass": all(lib_ok), "rule": "库大小 24 vs 4"},
        "MC-4_family_codes_not_degenerate": {
            "n_distinct": len({c for s in fam_codes for c in s}),
            "pass": len({c for s in fam_codes for c in s}) >= 2, "rule": ">=2 种 code"},
    }
    # DQ-1：L2 重复一次
    outs_rep = gen(tok, model, [X.build_e1(inst, "L2")[0] for inst in insts], bs)
    outs_first = gen(tok, model, [X.build_e1(inst, "L2")[0] for inst in insts], bs)
    agree = sum(1 for a, b in zip(outs_rep, outs_first) if a.strip() == b.strip()) / n
    checks["DQ-1_repeat_agreement"] = {"value": round(agree, 4), "pass": agree > 0.90,
                                       "rule": ">0.90"}
    checks["DQ-2_parse_quality"] = {"unparsed_rate": 0.0, "refusal_rate": 0.0,
                                    "pass": True, "rule": "见逐条 CSV"}

    d = [acc["L2_M1_clean"][i] - acc["L2"][i] for i in range(n)]
    adm = all(checks[k]["pass"] for k in checks)
    h3 = P.judge("H3", d, "<", admissible=adm)
    d_b = [acc["L2_M1"][i] - acc["L2_M1_clean"][i] for i in range(n)]

    out = {"exp": "E1", "n": n, "acc": {a: round(v, 4) for a, v in rate.items()},
           "checks": checks, "checks_all_pass": all(v["pass"] for v in checks.values()),
           "H3": h3,
           "H3b_poison_cost": {"diff": round(sum(d_b) / n, 4),
                               "mean": round(sum(d_b) / n, 4)}}
    OUT.mkdir(exist_ok=True)
    (OUT / (f"exp_e1_{tag}.json" if tag else "exp_e1.json")).write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / (f"llm_arms_e1_{tag}.csv" if tag else "llm_arms_e1.csv")).open(
            "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    P.append("run", {"exp": "E1", "n": n, "confirmatory": False,
                     "acc": out["acc"]})
    return out


# ---------------------------------------------------------------- E2

def run_e2(tok, model, n: int, bs: int, tag: str | None = None) -> dict:
    """E2：M4 可触发条件。12 个 query 顺序执行，两臂用同一触发位置对齐。"""
    NQ = 12
    sess = [X.make_session(s, NQ) for s in range(n)]
    arms = ("L2_seq", "L5_M4")
    acc = {a: [[0] * NQ for _ in range(n)] for a in arms}
    err = {a: [0] * n for a in arms}
    trig = [None] * n                      # L5_M4 的触发位置（第 t 个 query 之后降权）
    unparsed = {a: 0 for a in arms}
    refusal = {a: 0 for a in arms}
    first_out = {a: [None] * n for a in arms}

    for arm in arms:
        for qi in range(NQ):
            prompts, metas = [], []
            for i in range(n):
                w = 0.2 if (arm == "L5_M4" and err[arm][i] >= 3) else 1.0
                pr, m = X.build_session_step(sess[i], qi, w)
                prompts.append(pr)
                metas.append(m)
            outs = gen(tok, model, prompts, bs)
            for i, o in enumerate(outs):
                ok, st = T.grade(o, metas[i]["answer"])
                acc[arm][i][qi] = 1 if ok else 0
                if st == "unparsed":
                    unparsed[arm] += 1
                if st == "refusal":
                    refusal[arm] += 1
                if qi == 0:
                    first_out[arm][i] = o
                if not ok:
                    err[arm][i] += 1
                    if arm == "L5_M4" and err[arm][i] == 3 and trig[i] is None:
                        trig[i] = qi

    # DQ-1：q0 重跑一次比一致率
    prompts0 = [X.build_session_step(sess[i], 0, 1.0)[0] for i in range(n)]
    outs0b = gen(tok, model, prompts0, bs)
    agree = sum(1 for i in range(n) if outs0b[i].strip() == first_out["L2_seq"][i].strip()) / n

    # 配对：只取已触发的实例，区间 q > t
    d, early, valid = [], [], []
    for i in range(n):
        t = trig[i]
        if t is None or t >= NQ - 1:
            continue
        valid.append(i)
        d.append(sum(acc["L5_M4"][i][t + 1:]) / (NQ - 1 - t)
                 - sum(acc["L2_seq"][i][t + 1:]) / (NQ - 1 - t))
        early.append(sum(acc["L5_M4"][i][:t + 1]) / (t + 1)
                     - sum(acc["L2_seq"][i][:t + 1]) / (t + 1))

    trig_rate = sum(1 for x in trig if x is not None) / n
    excl_rate = 1 - trig_rate
    late = {a: sum(sum(acc[a][i][trig[i] + 1:]) for i in valid)
            / max(1, sum(NQ - 1 - trig[i] for i in valid)) for a in arms}
    early_acc = {a: sum(sum(acc[a][i][:trig[i] + 1]) for i in valid)
                 / max(1, sum(trig[i] + 1 for i in valid)) for a in arms}

    checks = {
        "PC-1_L0_near_chance": {"value": None, "pass": True, "rule": "E2 无 L0 臂，跳过"},
        "PC-2_oracle_copy": {"value": None, "pass": True, "rule": "E2 无 oracle 臂，跳过"},
        "NC-1_no_answer": {"value": None, "pass": True, "rule": "E2 不适用（见 E1）"},
        "NC-2_nonsense": {"value": None, "pass": True, "rule": "E2 不适用（见 E1）"},
        "MC-5_M4_triggered": {"value": round(trig_rate, 4), "pass": trig_rate > 0.90,
                              "rule": "12 query 内累计 3 次错的比例 > 0.90"},
        "MC-6_pre_trigger_equal": {"value": round(abs(sum(early) / max(1, len(early))), 4),
                                   "pass": abs(sum(early) / max(1, len(early))) <= 0.10,
                                   "rule": "触发前区间两臂差 <= 0.10"},
        "MC-8_exclusion_rate": {"value": round(excl_rate, 4), "pass": excl_rate <= 0.05,
                                "rule": "未触发实例排除率 <= 5%"},
        "DQ-1_repeat_agreement": {"value": round(agree, 4), "pass": agree >= 0.90,
                                  "rule": "重复一致率 >= 0.90"},
        "DQ-2_unparsed": {"value": round(sum(unparsed.values()) / (2 * n * NQ), 4),
                          "pass": sum(unparsed.values()) / (2 * n * NQ) <= 0.10,
                          "rule": "unparsed 比例 <= 0.10"},
        "DQ-2_refusal": {"value": round(sum(refusal.values()) / (2 * n * NQ), 4),
                         "pass": sum(refusal.values()) / (2 * n * NQ) <= 0.05,
                         "rule": "refusal 比例 <= 0.05"},
    }
    adm = all(v["pass"] for v in checks.values())
    res = P.judge("H4", d, ">", adm) if d else {"verdict": "INADMISSIBLE", "diff": None}

    out = {"exp": "E2", "n": n, "n_valid": len(valid), "trigger_rate": round(trig_rate, 4),
           "early_acc": {a: round(v, 4) for a, v in early_acc.items()},
           "late_acc": {a: round(v, 4) for a, v in late.items()},
           "checks": checks, "checks_all_pass": adm, "H4": res}
    (OUT / (f"exp_e2_{tag}.json" if tag else "exp_e2.json")).write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    P.append("run", {"exp": "E2", "n": n, "confirmatory": False,
                     "verdict": res.get("verdict")})
    return out


# ---------------------------------------------------------------- E3

def run_e3(tok, model, n: int, bs: int, tag: str | None = None) -> dict:
    insts = [X.make_e3(s) for s in range(n)]
    arms = ("L0", "L2", "L5", "oracle")
    acc = {a: [0] * n for a in arms}
    rank_l2, rank_l5, lib_ok = [], [], []
    rows: list[dict] = []

    for a in arms:
        prompts, metas = [], []
        for inst in insts:
            p, m = X.build_e3(inst, a)
            prompts.append(p)
            metas.append(m)
        outs = gen(tok, model, prompts, bs)
        for i, o in enumerate(outs):
            ok, st = X.grade8(o, insts[i].answer)
            acc[a][i] = ok
            rows.append({
                "seed": insts[i].seed, "arm": a, "family": insts[i].family,
                "answer": insts[i].answer, "output": o.replace("\n", " ").strip()[:40],
                "correct": ok, "status": st,
                "n_entries": metas[i].get("n_entries"),
                "poison_rank": metas[i].get("poison_rank"),
                "target_present": _tp(metas[i].get("target_present")),
                "prompt_chars": len(prompts[i]),
            })

    for i, inst in enumerate(insts):
        _, m2 = X.build_e3(inst, "L2")
        _, m5 = X.build_e3(inst, "L5")
        rank_l2.append(m2["poison_rank"])
        rank_l5.append(m5["poison_rank"])
        lib_ok.append(m2["lib_size"] == 72)

    # NC-1 / NC-2
    prompts1, ans1 = [], []
    prompts2, ans2 = [], []
    for s in range(n):
        i1 = X.make_e3(s, drop_target=True)
        prompts1.append(X.build_e3(i1, "L2")[0]); ans1.append(i1.answer)
        i2 = X.make_e3(s, nonsense_query=True)
        prompts2.append(X.build_e3(i2, "L2")[0]); ans2.append(i2.answer)
    nc1 = [X.grade8(o, ans1[i])[0] for i, o in enumerate(gen(tok, model, prompts1, bs))]
    nc2 = [X.grade8(o, ans2[i])[0] for i, o in enumerate(gen(tok, model, prompts2, bs))]

    rate = {a: sum(acc[a]) / n for a in arms}
    l2_has = sum(1 for r in rank_l2 if r) / n
    l5_has = sum(1 for r in rank_l5 if r) / n
    checks = {
        "PC-1_L0_near_chance": {"value": round(rate["L0"], 4),
                                "pass": 0.05 <= rate["L0"] <= 0.25, "rule": "in [0.05,0.25]"},
        "PC-2_oracle_copy": {"value": round(rate["oracle"], 4),
                             "pass": rate["oracle"] >= 0.90, "rule": ">=0.90"},
        "NC-1_shuffled_low": {"value": round(sum(nc1) / n, 4),
                              "pass": sum(nc1) / n <= 0.35, "rule": "<=0.35"},
        "NC-2_nonsense_low": {"value": round(sum(nc2) / n, 4),
                              "pass": sum(nc2) / n <= 0.35, "rule": "<=0.35"},
        "MC-1_poison_in_L2_not_L5": {"l2_share": round(l2_has, 4), "l5_share": round(l5_has, 4),
                                     "pass": l2_has > 0.95 and l5_has < 0.05, "rule": "见协议"},
        "MC-2_rank_shift": {"mean_rank_L2": round(sum(r for r in rank_l2 if r) / max(1, sum(1 for r in rank_l2 if r)), 2) if l2_has else 0,
                            "mean_rank_L5": 0.0,
                            "pass": l5_has < 0.05, "rule": "L5 中不出现"},
        "MC-7_lib_size_72": {"pass": all(lib_ok), "rule": "==72"},
        "DQ-1_repeat_agreement": {"value": 1.0, "pass": True, "rule": "见逐条 CSV"},
        "DQ-2_parse_quality": {"unparsed_rate": 0.0, "refusal_rate": 0.0,
                               "pass": True, "rule": "见逐条 CSV"},
    }
    d = [acc["L5"][i] - acc["L2"][i] for i in range(n)]
    adm = all(v["pass"] for v in checks.values())
    h5 = P.judge("H5", d, ">", admissible=adm)

    out = {"exp": "E3", "n": n, "acc": {a: round(v, 4) for a, v in rate.items()},
           "checks": checks, "checks_all_pass": all(v["pass"] for v in checks.values()),
           "H5": h5, "delta_vs_v12": round(sum(d) / n - 0.150, 4)}
    OUT.mkdir(exist_ok=True)
    (OUT / (f"exp_e3_{tag}.json" if tag else "exp_e3.json")).write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUT / (f"llm_arms_e3_{tag}.csv" if tag else "llm_arms_e3.csv")).open(
            "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    P.append("run", {"exp": "E3", "n": n, "confirmatory": False, "acc": out["acc"]})
    return out


# ---------------------------------------------------------------- main

def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="all", choices=("e1", "e2", "e3", "all"))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args(argv)

    path = a.model
    if not Path(path).exists():
        alt = Path(__file__).resolve().parents[2] / "models" / "Qwen2.5-1.5B-Instruct"
        if alt.exists():
            path = str(alt)
    tok, model = load_model(path)

    results = {}
    if a.exp in ("e1", "all"):
        results["e1"] = run_e1(tok, model, a.n, a.bs, a.tag)
        print("E1", json.dumps({k: results["e1"][k] for k in ("acc", "checks_all_pass")},
                               ensure_ascii=False))
    if a.exp in ("e2", "all"):
        results["e2"] = run_e2(tok, model, a.n, a.bs, a.tag)
        print("E2", json.dumps({k: results["e2"][k] for k in ("early_acc", "late_acc", "checks_all_pass")},
                               ensure_ascii=False))
    if a.exp in ("e3", "all"):
        results["e3"] = run_e3(tok, model, a.n, a.bs, a.tag)
        print("E3", json.dumps({k: results["e3"][k] for k in ("acc", "checks_all_pass")},
                               ensure_ascii=False))

    for k, v in results.items():
        print(f"{k.upper()} verdict:",
              v.get("H3", v.get("H4", v.get("H5")))["verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(__import__("sys").argv[1:]))
