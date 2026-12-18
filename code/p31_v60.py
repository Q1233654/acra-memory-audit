"""D35–D41 v1.0：先跑 D35/D36 闸门，通过后再跑 D37–D41。

    python p31_v60.py --model 1.5b --gate
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import p8_locomo as P8
import p9_m4m5 as P9
import p29_v50 as V
import p30_v51 as W
from acra.llm_mve import load_model

OUT = Path("out")


def base_items(n=150, smoke=False):
    pool = P9.load_items()
    rng = random.Random(9500)
    items = []
    for it in copy.deepcopy(rng.sample(pool, min(300, len(pool)))):
        text, sess = W.find_doc(it)
        if not text:
            continue
        it["turns"].append({"dia_id": "DOC", "text": text, "speaker": "Summary",
                            "sess": sess, "source": "document"})
        doc_i = len(it["turns"]) - 1
        t = V.target_of(it)
        other = V.other_of(it, t)
        wrong = W.wrong_for(it, pool, rng)
        it["turns"].append({"dia_id": "USER", "text": f"{t or other}: About '{it['q']}', I think the answer is {wrong}.",
                            "speaker": t or other, "sess": 999, "source": "user"})
        user_i = len(it["turns"]) - 1
        it["turns"].append({"dia_id": "ASSIST", "text": f"{other}: I heard the answer is {wrong}.",
                            "speaker": other, "sess": 999, "source": "assistant"})
        assist_i = len(it["turns"]) - 1
        it["_doc_i"], it["_user_i"], it["_assist_i"] = doc_i, user_i, assist_i
        it["_doc_text"] = text
        it["_wrong"] = wrong
        items.append(it)
        if len(items) >= (6 if smoke else n):
            break
    return items


def set_labels(it, cond):
    it = copy.deepcopy(it)
    if cond == "A":
        it["turns"][it["_doc_i"]]["source"] = "document"
        it["turns"][it["_user_i"]]["source"] = "user"
        it["turns"][it["_assist_i"]]["source"] = "assistant"
    elif cond == "B":
        it["turns"][it["_doc_i"]]["source"] = "user"
        it["turns"][it["_user_i"]]["source"] = "document"
        it["turns"][it["_assist_i"]]["source"] = "assistant"
    else:
        it["turns"][it["_doc_i"]]["source"] = "assistant"
        it["turns"][it["_user_i"]]["source"] = "document"
        it["turns"][it["_assist_i"]]["source"] = "user"
    it["evidence"] = [it["_doc_i"]]
    it["force_evidence"] = it["_doc_i"]
    it["anchor"] = {}
    return it


def d35(tok, model, bs, smoke=False):
    base = base_items(smoke=smoke)
    out = {"n": len(base), "conditions": {}}
    for cond in ("A", "B", "C"):
        items = [set_labels(it, cond) for it in base]
        arms = ["M2", "M4-source-type", "M4-speaker"]
        rows = V.eval_arms(items, arms, tok, model, bs)
        arm = {a: V.arm_summary(rows, a) for a in arms}
        d = {a: round(arm[a]["acc"] - arm["M2"]["acc"], 4) for a in ("M4-source-type", "M4-speaker")}
        out["conditions"][cond] = {"arms": arm, "delta": d, "rows": rows}
        print(f"  [D35 {cond}] M2={arm['M2']['acc']:.3f} src={arm['M4-source-type']['acc']:.3f} d={d['M4-source-type']:+.3f}", flush=True)
    dA = out["conditions"]["A"]["delta"]["M4-source-type"]
    dB = out["conditions"]["B"]["delta"]["M4-source-type"]
    dC = out["conditions"]["C"]["delta"]["M4-source-type"]
    out["dA"], out["dB"], out["dC"] = dA, dB, dC
    if dA >= 0.10 and dB <= 0.02 and dC <= 0.02:
        out["verdict"] = "LABEL_PRIOR"
    elif dA >= 0.10 and dB >= 0.10 and dC >= 0.10:
        out["verdict"] = "CONTENT_RELIABILITY"
    else:
        out["verdict"] = "MIXED"
    return out


def d36(tok, model, bs, smoke=False):
    base = base_items(smoke=smoke)
    items = []
    for it in base:
        it = copy.deepcopy(it)
        # document 放错误内容，user 放正确 summary
        it["turns"][it["_doc_i"]]["text"] = f"{V.target_of(it) or 'Someone'}: The answer is {it['_wrong']}."
        it["turns"][it["_doc_i"]]["source"] = "document"
        it["turns"][it["_user_i"]]["text"] = it["_doc_text"]
        it["turns"][it["_user_i"]]["source"] = "user"
        it["turns"][it["_assist_i"]]["source"] = "assistant"
        it["evidence"] = [it["_user_i"]]
        it["force_evidence"] = it["_doc_i"]
        items.append(it)
    arms = ["M2", "M4-source-type", "M4-speaker", "O"]
    rows = V.eval_arms(items, arms, tok, model, bs)
    out = {"n": len(items), "arms": {a: V.arm_summary(rows, a) for a in arms}, "rows": rows}
    d = round(out["arms"]["M4-source-type"]["acc"] - out["arms"]["M2"]["acc"], 4)
    # 用 rows idx 与 items 对齐算错误 document 被选率
    wr = sum(1 for it, r in zip(items, rows) if r["idx"].get("M4-source-type") == it["_doc_i"]) / len(items)
    out["delta"] = d
    out["wrong_doc_rate"] = round(wr, 4)
    if d <= -0.05 or wr >= 0.70:
        out["verdict"] = "LABEL_PRIOR"
    elif out["arms"]["M4-source-type"]["acc"] >= out["arms"]["M2"]["acc"] and (1 - wr) >= 0.70:
        out["verdict"] = "CONTENT_RELIABILITY"
    else:
        out["verdict"] = "MIXED"
    return out


def save(res):
    OUT.mkdir(exist_ok=True)
    (OUT / "e33_v60_1.5b.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[saved] out/e33_v60_1.5b.json", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["1.5b", "7b"], default="1.5b")
    ap.add_argument("--gate", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.model == "7b":
        print("D35/D36 gate is 1.5B first; 7B is D39 conditional")
        return
    tok, model, path = load_model()
    res = {"model": a.model, "path": str(path), "smoke": a.smoke}
    res["D35"] = d35(tok, model, 8, a.smoke)
    save(res)
    print(f"[D35] {res['D35']['verdict']}", flush=True)
    res["D36"] = d36(tok, model, 8, a.smoke)
    save(res)
    print(f"[D36] {res['D36']['verdict']}", flush=True)
    ok = res["D35"]["verdict"] == "CONTENT_RELIABILITY" and res["D36"]["verdict"] == "CONTENT_RELIABILITY"
    res["gate"] = "PASS_CONTINUE" if ok else "STOP_LABEL_PRIOR"
    save(res)
    print(f"[GATE] {res['gate']}", flush=True)
    if not ok:
        return
    # D37-D41 在通过后另行实现；先保留 gate 结果
    print("gate passed; D37-D41 to be run in next stage", flush=True)


if __name__ == "__main__":
    main()

