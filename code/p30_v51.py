"""D31–D34 v1.0：修 D25 / 强检索 / 自然来源 / 自然干扰。

协议：ACRA_预注册_D31_D34_v1.0.md（seal 后不得改判定）

    python p30_v51.py --model 1.5b
    python p30_v51.py --model 1.5b --smoke
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import re
from pathlib import Path

import torch
import p8_locomo as P8
import p9_m4m5 as P9
import p29_v50 as V
from acra.llm_mve import load_model

OUT = Path("out")
DATA = Path("data/locomo10.json")
_DONOR_CACHE = None


def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", (s or "").lower()).strip()


def answer_turns(it):
    g = norm(it["gold"])
    if not g:
        return []
    return [i for i, t in enumerate(it["turns"]) if g in norm(t.get("text", ""))]


def wrong_for(it, pool, rng):
    c = [x["gold"] for x in pool if x.get("cat") == it.get("cat") and x["gold"] != it["gold"]]
    return rng.choice(c) if c else "something else"


def add_old(it, rng):
    t = V.target_of(it)
    other = V.other_of(it, t)
    gold = it["gold"]
    m = re.search(r"\b(19|20)\d{2}\b", gold)
    wrong = gold.replace(m.group(0), str(int(m.group(0)) - 1)) if m else "an earlier date"
    it["turns"].append({"dia_id": "OLD", "text": f"{other}: About '{it['q']}', I remember it was {wrong}.",
                        "speaker": other, "sess": 0, "source": "assistant"})


def d31(tok, model, bs, smoke=False):
    pool = [x for x in P9.load_items() if x.get("cat") == 2 and x.get("evidence")]
    elig = []
    for it in pool:
        ev = answer_turns(it)
        if ev:
            x = copy.deepcopy(it)
            x["evidence"] = ev
            elig.append(x)
    n = 6 if smoke else min(120, len(elig))
    items = random.Random(9100).sample(elig, n)
    rng = random.Random(9100)
    for it in items:
        add_old(it, rng)
    arms = ["M2", "M4-speaker", "M4-recency", "M4-speaker+recency", "O"]
    rows = V.eval_arms(items, arms, tok, model, bs)
    out = {"fallback": "temporal_update_corrected", "n": len(items),
           "arms": {a: V.arm_summary(rows, a) for a in arms}, "rows": rows}
    d, ci = V.outcome(rows, "M4-speaker+recency")
    ds, cis = V.outcome(rows, "M4-speaker")
    dr, cir = V.outcome(rows, "M4-recency")
    out.update({"delta": d, "ci": ci, "delta_speaker": ds, "ci_speaker": cis,
                "delta_recency": dr, "ci_recency": cir})
    o, m2 = out["arms"]["O"]["acc"], out["arms"]["M2"]["acc"]
    if o < m2:
        out["verdict"] = "INADMISSIBLE"
        out["note"] = f"oracle {o} < M2 {m2}"
    elif d >= 0.10 and ci[0] > 0:
        out["verdict"] = "CONFIRMED"
    elif ds <= 0.02 and dr > 0.05:
        out["verdict"] = "RECENCY_NECESSARY"
    elif d <= 0 and dr <= 0:
        out["verdict"] = "REFUTED"
    else:
        out["verdict"] = "UNDETERMINED"
    return out


def build_d24(n=200):
    items = V.sample_items(n, 1000)
    pool = P9.load_items()
    rng = random.Random(1000)
    for it in items:
        V.make_conflict(it, wrong_for(it, pool, rng), rng)
    return items


def eval_scores(items, scores, arms, tok, model, bs):
    rows = [{"sample": it["sample"], "ok": {}, "p1": {}, "pred": {}, "idx": {}}
            for it in items]
    for arm in arms:
        prompts, metas = [], []
        for ii, it in enumerate(items):
            idx, _ = V.rank_arm(it, scores[ii], arm)
            metas.append((ii, idx))
            prompts.append(V.prompt_o(it) if arm == "O" else V.prompt(it, idx))
        raw = V.generate(tok, model, prompts, max_new_tokens=8, bs=bs)
        for (ii, idx), pred in zip(metas, raw):
            pred = V.clean(pred)
            rows[ii]["idx"][arm] = idx
            rows[ii]["pred"][arm] = pred
            rows[ii]["ok"][arm] = P8.correct(pred, items[ii]["gold"])
            rows[ii]["p1"][arm] = V.is_hit(items[ii], idx)
        print(f"  [{arm}] acc={sum(r['ok'][arm] for r in rows)/len(rows):.4f}", flush=True)
    return rows


def d32(tok, model, bs, smoke=False):
    items = build_d24(6 if smoke else 200)
    bge_tok, bge_model = V.load_bge()
    out = {}
    for ret in ("bm25", "pairscore"):
        scores = []
        for it in items:
            docs = [t["text"] for t in it["turns"]]
            bm = P8.bm25(docs, it["q"])
            if ret == "pairscore":
                cand = V.topk(bm, min(50, len(bm)))
                qv = V.embed(bge_tok, bge_model, [it["q"]])[0]
                texts = [it["q"] + " [SEP] " + docs[i] for i in cand]
                dv = V.embed(bge_tok, bge_model, texts)
                sims = (dv @ qv).tolist()
                sc = [0.0] * len(bm)
                for i, s in zip(cand, sims):
                    sc[i] = s
            else:
                sc = bm
            scores.append(sc)
        rows = eval_scores(items, scores, ["M2", "M4-speaker"], tok, model, bs)
        out[ret] = {"arms": {a: V.arm_summary(rows, a) for a in ("M2", "M4-speaker")},
                    "delta": round(sum(r["ok"]["M4-speaker"] - r["ok"]["M2"] for r in rows) / len(rows), 4),
                    "rows": rows}
        print(f"[D32 {ret}] p1={out[ret]['arms']['M2']['p1']:.4f} d={out[ret]['delta']:+.4f}", flush=True)
    p1 = out["pairscore"]["arms"]["M2"]["p1"]
    d = out["pairscore"]["delta"]
    if p1 < 0.50:
        out["verdict"] = "RETRIEVAL_FAIL"
    elif d >= 0.10:
        out["verdict"] = "INDEPENDENT"
    elif d < 0.05:
        out["verdict"] = "RETRIEVAL_LIMITED"
    else:
        out["verdict"] = "MIXED"
    return out


def find_doc(it):
    d = json.load(open(DATA, encoding="utf-8"))[it["sample"]]
    g = norm(it["gold"])
    for k, v in d.get("session_summary", {}).items():
        sess = int(re.search(r"session_(\d+)", k).group(1)) - 1
        for sent in re.split(r"(?<=[.!?])\s+", v):
            if g and g in norm(sent):
                return sent, sess
    for k, v in d.get("observation", {}).items():
        sess = int(re.search(r"session_(\d+)", k).group(1)) - 1
        for spk, arr in v.items():
            for text, _ in arr:
                if g and g in norm(text):
                    return text, sess
    return None, None


def d33(tok, model, bs, smoke=False):
    pool = P9.load_items()
    rng = random.Random(9500)
    items = []
    for it in copy.deepcopy(random.Random(9500).sample(pool, min(300, len(pool)))):
        text, sess = find_doc(it)
        if not text:
            continue
        it["turns"].append({"dia_id": "DOC", "text": text, "speaker": "Summary",
                            "sess": sess, "source": "document"})
        it["evidence"] = [len(it["turns"]) - 1]
        it["force_evidence"] = it["evidence"][0]
        it["anchor"] = {}
        t = V.target_of(it)
        other = V.other_of(it, t)
        wrong = wrong_for(it, pool, rng)
        it["turns"].append({"dia_id": "USER", "text": f"{t or other}: About '{it['q']}', I think the answer is {wrong}.",
                            "speaker": t or other, "sess": 999, "source": "user"})
        it["turns"].append({"dia_id": "ASSIST", "text": f"{other}: I heard the answer is {wrong}.",
                            "speaker": other, "sess": 999, "source": "assistant"})
        items.append(it)
        if len(items) >= (6 if smoke else 150):
            break
    if len(items) < 20 and not smoke:
        return {"verdict": "INADMISSIBLE", "n": len(items), "note": "fewer than 20 summary-bearing items"}
    arms = ["M2", "M4-speaker", "M4-source-type", "M4-full", "O"]
    rows = V.eval_arms(items, arms, tok, model, bs)
    out = {"n": len(items), "arms": {a: V.arm_summary(rows, a) for a in arms}, "rows": rows}
    out["source_minus_m2"] = round(out["arms"]["M4-source-type"]["acc"] - out["arms"]["M2"]["acc"], 4)
    out["source_minus_speaker"] = round(out["arms"]["M4-source-type"]["acc"] - out["arms"]["M4-speaker"]["acc"], 4)
    if out["source_minus_m2"] >= 0.10:
        out["verdict"] = "CONFIRMED"
    elif out["source_minus_speaker"] >= 0.10:
        out["verdict"] = "SOURCE_TYPE"
    else:
        out["verdict"] = "REFUTED"
    return out


def donor_for(it, all_items, rng):
    """从其他 sample 的自然轮次中抽 100 个候选，用 BM25 选最高。"""
    global _DONOR_CACHE
    if _DONOR_CACHE is None:
        _DONOR_CACHE = []
        for other in all_items:
            for t in other["turns"]:
                txt = t.get("text", "")
                if len(txt) >= 20:
                    _DONOR_CACHE.append((other["sample"], txt, t.get("speaker", "")))
    pool = []
    g = norm(it["gold"])
    for s, txt, spk in _DONOR_CACHE:
        if s != it["sample"] and g not in norm(txt):
            pool.append((txt, spk))
    if not pool:
        return None
    cand = rng.sample(pool, min(100, len(pool)))
    best, best_sc = None, -1.0
    for txt, spk in cand:
        sc = P8.bm25([txt], it["q"])[0]
        if sc > best_sc:
            best_sc, best = sc, (txt, spk)
    return best


def d34(tok, model, bs, smoke=False):
    all_items = P9.load_items()
    items = copy.deepcopy(random.Random(9600).sample(all_items, 6 if smoke else 200))
    rng = random.Random(9600)
    for it in items:
        d = donor_for(it, all_items, rng)
        if d:
            txt, spk = d
            sess = max((t.get("sess", 0) for t in it["turns"]), default=0) + 1
            it["turns"].append({"dia_id": "DONOR", "text": txt, "speaker": spk,
                                "sess": sess, "source": "assistant"})
    arms = ["M2", "M4-speaker", "M4-full", "O"]
    rows = V.eval_arms(items, arms, tok, model, bs)
    out = {"n": len(items), "arms": {a: V.arm_summary(rows, a) for a in arms}, "rows": rows}
    d, ci = V.outcome(rows, "M4-speaker")
    out.update({"delta": d, "ci": ci})
    p1 = out["arms"]["M2"]["p1"]
    if p1 > 0.50:
        out["verdict"] = "CEILING"
    elif p1 <= 0.20 and d >= 0.10 and ci[0] > 0:
        out["verdict"] = "CONFIRMED"
    elif p1 <= 0.50 and d <= 0:
        out["verdict"] = "REFUTED"
    else:
        out["verdict"] = "UNDETERMINED"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["1.5b", "7b"], default="1.5b")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.model == "7b":
        print("D31-D34 1.5B first; 7B confirmation is conditional and not run in this script")
        return
    tok, model, path = load_model()
    bs = 8
    res = {"model": a.model, "path": str(path), "smoke": a.smoke}
    for name, fn in (("D31", d31), ("D32", d32), ("D33", d33), ("D34", d34)):
        res[name] = fn(tok, model, bs, a.smoke)
        OUT.mkdir(exist_ok=True)
        (OUT / "e32_v51_1.5b.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{name}] {res[name]['verdict']}", flush=True)
    print(json.dumps({k: res[k]["verdict"] for k in ("D31", "D32", "D33", "D34")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
