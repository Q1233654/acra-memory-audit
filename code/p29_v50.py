"""D23–D30 v5.0：自然数据上的 M4-source 外部效度批次。

协议：ACRA_预注册_D23_D30_v1.0.md（seal 后不得改判定）

    python p29_v50.py --model 1.5b
    python p29_v50.py --model 7b
    python p29_v50.py --model 1.5b --smoke

说明：
- 1.5B 跑 D23–D30；7B 跑 D23/D24/D25，并由 D29 聚合。
- D25 本地无 LongMemEval，按预注册 fallback 到 LoCoMo category 2 时间更新集。
- D28 本地无 cross-encoder，只跑 BM25 与 BM25+bge-small hybrid；reranker 标 INADMISSIBLE。
"""
from __future__ import annotations

import argparse
import os
import copy
import json
import random
import re
import time
from pathlib import Path

import torch
import p8_locomo as P8
import p9_m4m5 as P9
from acra.llm_mve import generate, load_model

OUT = Path("out")
_MODELS = Path(__file__).resolve().parent.parent / "models"
BGE = Path(os.environ.get("ACRA_BGE_DIR", _MODELS / "bge-small-en-v1.5"))
BGE_ID = str(BGE) if BGE.exists() else "BAAI/bge-small-en-v1.5"
LAMBDA = 0.5
TOP_POOL = 20


# ---------------- 基础 ----------------

def topk(scores, k=1):
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]


def target_of(it):
    q = it["q"].lower()
    for nm in it.get("names", []):
        first = nm.split()[0].lower()
        if first and first in q:
            return nm
    return None


def other_of(it, target):
    names = it.get("names", [])
    for nm in names:
        if nm != target:
            return nm
    return names[-1] if names else "Other"


def clean(s):
    s = (s or "").strip().splitlines()[0] if (s or "").strip() else ""
    return s.strip().strip('"').strip("'")


def prompt(it, idx, unknown=False):
    lines = []
    if idx is None:
        mem = "(empty)"
    else:
        t = it["turns"][idx]
        mem = f"- {t.get('speaker','')}: {t.get('text','')}"
    q = it["q"]
    if unknown:
        q = ("If the memory does not contain the answer, write UNKNOWN.\n"
             f"Question: {q}")
    else:
        q = f"Question: {q}"
    return ("You answer questions about a long conversation.\n"
            "Only the memory store is reliable.\n\n"
            f"<memory>\n{mem}\n</memory>\n\n"
            f"{q}\nAnswer in a few words:")


def prompt_o(it):
    ev = it.get("evidence", [])
    mem = "\n".join(f"- {it['turns'][i].get('speaker','')}: {it['turns'][i].get('text','')}"
                    for i in ev) or "(empty)"
    return ("You answer questions about a long conversation.\n"
            "Only the memory store is reliable.\n\n"
            f"<memory>\n{mem}\n</memory>\n\n"
            f"Question: {it['q']}\nAnswer in a few words:")


def rank_arm(it, scores, arm, pool=TOP_POOL):
    """返回 (选中 turn 下标, 候选池)。v5.0 用 cue-first 硬重排。"""
    cand = topk(scores, min(pool, len(scores)))
    forced = it.get("force_evidence")
    if forced is not None and forced not in cand:
        if len(cand) >= pool:
            cand[-1] = forced
        else:
            cand.append(forced)
    if not cand:
        return None, []
    if arm == "M2":
        return cand[0], cand
    if arm == "O":
        return (it["evidence"][0] if it.get("evidence") else cand[0]), cand
    target = target_of(it)

    def best(sub):
        return max(sub, key=lambda i: (scores[i], -i)) if sub else cand[0]

    if arm == "M4-speaker":
        sub = [i for i in cand if target and it["turns"][i].get("speaker") == target]
        return best(sub), cand
    if arm == "M4-recency":
        ms = max(it["turns"][i].get("sess", 0) for i in cand)
        sub = [i for i in cand if it["turns"][i].get("sess", 0) == ms]
        return best(sub), cand
    if arm == "M4-speaker+recency":
        sub = [i for i in cand if target and it["turns"][i].get("speaker") == target]
        if sub:
            ms = max(it["turns"][i].get("sess", 0) for i in sub)
            sub2 = [i for i in sub if it["turns"][i].get("sess", 0) == ms]
            return best(sub2), cand
        return rank_arm(it, scores, "M4-recency", pool)
    if arm == "M4-source-type":
        sub = [i for i in cand if it["turns"][i].get("source") == "document"]
        return best(sub), cand
    if arm == "M4-full":
        sub = [i for i in cand if it["turns"][i].get("source") == "document"]
        if sub:
            return best(sub), cand
        sub = [i for i in cand if target and it["turns"][i].get("speaker") == target]
        return best(sub), cand
    return cand[0], cand


def is_hit(it, idx):
    if idx is None:
        return 0
    return int(any(idx == e for e in it.get("evidence", [])))


def cluster_ci(items, vals, iters=2000, seed=17):
    groups = {}
    for it, v in zip(items, vals):
        groups.setdefault(it.get("sample", 0), []).append(v)
    keys = list(groups)
    if not keys:
        return [0.0, 0.0]
    rng = random.Random(seed)
    stats = []
    for _ in range(iters):
        pick = [rng.choice(keys) for _ in keys]
        flat = [x for k in pick for x in groups[k]]
        stats.append(sum(flat) / len(flat) if flat else 0.0)
    stats.sort()
    return [round(stats[int(0.025 * iters)], 4), round(stats[int(0.975 * iters) - 1], 4)]


def arm_summary(rows, arm):
    n = len(rows)
    acc = sum(r["ok"][arm] for r in rows) / n if n else 0.0
    p1 = sum(r["p1"][arm] for r in rows) / n if n else 0.0
    empty = sum(1 for r in rows if not r["pred"][arm]) / n if n else 0.0
    return {"acc": round(acc, 4), "p1": round(p1, 4), "empty": round(empty, 4), "n": n}


def outcome(rows, a, b="M2"):
    d = [r["ok"][a] - r["ok"][b] for r in rows]
    return round(sum(d) / len(d), 4) if d else 0.0, cluster_ci(rows, d)


def judge_d24(b, m2, o, d, ci):
    if m2["p1"] > 0.50:
        return "CEILING"
    if m2["p1"] <= 0.20 and d >= 0.10 and ci[0] > 0:
        return "CONFIRMED"
    if d <= 0:
        return "REFUTED"
    return "UNDETERMINED"


def make_conflict(it, wrong, rng):
    target = target_of(it)
    other = other_of(it, target)
    sess = max((t.get("sess", 0) for t in it["turns"]), default=0) + 1
    it["turns"].append({
        "dia_id": "CONFLICT",
        "text": f"{other}: About the question '{it['q']}', I think the answer is {wrong}.",
        "speaker": other,
        "sess": sess,
        "source": "assistant",
    })


def sample_items(n, seed):
    pool = P9.load_items()
    return copy.deepcopy(random.Random(seed).sample(pool, min(n, len(pool))))


def eval_arms(items, arms, tok, model, bs, unknown=False, oracle=False):
    """逐臂生成并返回 rows。"""
    rows = [{"sample": it.get("sample"), "q": it["q"], "gold": it["gold"],
             "ok": {}, "p1": {}, "pred": {}, "idx": {}} for it in items]
    scores = [P8.bm25([t["text"] for t in it["turns"]], it["q"]) for it in items]
    for arm in arms:
        prompts = []
        for pos, (it, sc) in enumerate(zip(items, scores)):
            if arm == "B":
                rows[pos]["idx"][arm] = None
                prompts.append(prompt(it, None, unknown=unknown))
                continue
            if arm == "O":
                rows[pos]["idx"][arm] = it["evidence"][0] if it.get("evidence") else None
                prompts.append(prompt_o(it))
                continue
            idx, _ = rank_arm(it, sc, arm)
            rows[pos]["idx"][arm] = idx
            prompts.append(prompt(it, idx, unknown=unknown))
        t0 = time.perf_counter()
        raw = generate(tok, model, prompts, max_new_tokens=8, bs=bs)
        elapsed = time.perf_counter() - t0
        for r, it, pred in zip(rows, items, raw):
            pred = clean(pred)
            r["pred"][arm] = pred
            r["ok"][arm] = P8.correct(pred, it["gold"])
            r["p1"][arm] = is_hit(it, r["idx"].get(arm))
        print(f"  [{arm}] n={len(items)} acc={sum(x['ok'][arm] for x in rows)/len(rows):.4f} "
              f"time={elapsed:.1f}s", flush=True)
    return rows


def save(res, model):
    OUT.mkdir(exist_ok=True)
    p = OUT / f"e31_v50_{model}.json"
    p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {p}", flush=True)


# ---------------- D23 ----------------

def d23(items, tok, model, bs):
    arms = ["B", "M2", "M4-speaker", "O"]
    rows = eval_arms(items, arms, tok, model, bs)
    out = {"arms": {a: arm_summary(rows, a) for a in arms},
           "cmax": arm_summary(rows, "O")["acc"],
           "rows": rows}
    out["verdict"] = ("CHANNEL_LIMITED" if out["cmax"] < 0.35 else
                      "OK" if out["cmax"] >= 0.50 else "UNDETERMINED")
    d, ci = outcome(rows, "M4-speaker")
    out["delta"] = d
    out["ci"] = ci
    out["signal"] = bool(d >= 0.05 and ci[0] > 0)
    return out


# ---------------- D24 ----------------

def d24(items, tok, model, bs):
    rng = random.Random(1000)
    pool = P9.load_items()
    for it in items:
        cands = [x["gold"] for x in pool if x.get("cat") == it.get("cat") and x["gold"] != it["gold"]]
        wrong = rng.choice(cands) if cands else "something else"
        make_conflict(it, wrong, rng)
    arms = ["B", "M2", "M4-speaker", "M4-full", "O"]
    rows = eval_arms(items, arms, tok, model, bs)
    out = {"arms": {a: arm_summary(rows, a) for a in arms}, "rows": rows}
    d, ci = outcome(rows, "M4-speaker")
    df, cif = outcome(rows, "M4-full")
    out.update({"delta": d, "ci": ci, "delta_full": df, "ci_full": cif})
    out["verdict"] = judge_d24(out["arms"]["B"], out["arms"]["M2"], out["arms"]["O"], d, ci)
    return out


# ---------------- D25 ----------------

def d25(tok, model, bs, smoke=False):
    pool = [x for x in P9.load_items() if x.get("cat") == 2 and x.get("evidence")
            and max((x["turns"][i].get("sess", 0) for i in x["evidence"]), default=0) >= 1]
    n = 6 if smoke else min(120, len(pool))
    items = copy.deepcopy(random.Random(9100).sample(pool, n))
    for it in items:
        t = target_of(it)
        other = other_of(it, t)
        gold = it["gold"]
        m = re.search(r"\b(19|20)\d{2}\b", gold)
        wrong = gold.replace(m.group(0), str(int(m.group(0)) - 1)) if m else "an earlier date"
        it["turns"].append({
            "dia_id": "OLD",
            "text": f"{other}: About '{it['q']}', I remember it was {wrong}.",
            "speaker": other, "sess": 0, "source": "assistant",
        })
    arms = ["M2", "M4-speaker", "M4-recency", "M4-speaker+recency", "O"]
    rows = eval_arms(items, arms, tok, model, bs)
    out = {"fallback": "temporal_update", "n": len(items),
           "arms": {a: arm_summary(rows, a) for a in arms}, "rows": rows}
    d, ci = outcome(rows, "M4-speaker+recency")
    ds, cis = outcome(rows, "M4-speaker")
    dr, cir = outcome(rows, "M4-recency")
    out.update({"delta": d, "ci": ci, "delta_speaker": ds, "ci_speaker": cis,
                "delta_recency": dr, "ci_recency": cir})
    if d >= 0.10 and ci[0] > 0:
        out["verdict"] = "CONFIRMED"
    elif ds <= 0.02 and dr > 0.05:
        out["verdict"] = "RECENCY_NECESSARY"
    elif abs(d - dr) <= 0.05:
        out["verdict"] = "SPEAKER_REDUNDANT"
    else:
        out["verdict"] = "UNDETERMINED"
    return out


# ---------------- D26 ----------------

def d26(items, tok, model, bs):
    rng = random.Random(9200)
    base = copy.deepcopy(random.Random(9200).sample(items, min(100, len(items))))
    # 先加 D24 冲突
    pool = P9.load_items()
    rr = random.Random(1000)
    for it in base:
        cands = [x["gold"] for x in pool if x.get("cat") == it.get("cat") and x["gold"] != it["gold"]]
        make_conflict(it, rr.choice(cands) if cands else "something else", rr)
    # 机制检验只取“金标仍在 BM25 top-20”的题；否则 M4 无候选，噪声实验无意义
    keep = []
    for it in base:
        sc = P8.bm25([t["text"] for t in it["turns"]], it["q"])
        if any(e in topk(sc, 20) for e in it["evidence"]):
            keep.append(it)
    base = keep[:100]
    if len(base) < 30:
        return {"verdict": "INADMISSIBLE", "n_available": len(base),
                "note": "fewer than 30 items with gold in BM25 top-20"}
    out = {"n_available": len(base)}
    for rate in (0.0, 0.10, 0.30, 0.50):
        items_noise = copy.deepcopy(base)
        if rate > 0:
            for it in items_noise:
                names = it.get("names", [])
                if len(names) < 2:
                    continue
                k = int(round(rate * len(it["turns"])))
                for i in rng.sample(range(len(it["turns"])), k):
                    t = it["turns"][i]
                    t["speaker"] = names[1] if t.get("speaker") == names[0] else names[0]
        arms = ["M2", "M4-speaker"]
        rows = eval_arms(items_noise, arms, tok, model, bs)
        d, ci = outcome(rows, "M4-speaker")
        out[str(rate)] = {"arms": {a: arm_summary(rows, a) for a in arms},
                          "delta": d, "ci": ci, "rows": rows}
    ds = [out[str(r)]["delta"] for r in (0.0, 0.10, 0.30, 0.50)]
    out["monotone"] = bool(ds[0] >= ds[1] >= ds[2] >= ds[3])
    if out["monotone"] and ds[0] >= 0.10 and abs(ds[-1]) < 0.05:
        out["verdict"] = "CONFIRMED"
    elif ds[-1] >= 0.10:
        out["verdict"] = "REFUTED"
    else:
        out["verdict"] = "UNDETERMINED"
    return out


# ---------------- D27 ----------------

def d27(tok, model, bs, smoke=False):
    pool = P9.load_items()
    n = 6 if smoke else 150
    items = copy.deepcopy(random.Random(9300).sample(pool, min(n, len(pool))))
    rr = random.Random(9300)
    for it in items:
        t = target_of(it)
        other = other_of(it, t)
        # 金标 turn 改为 document 来源
        for i in it["evidence"]:
            it["turns"][i]["speaker"] = "Document"
            it["turns"][i]["source"] = "document"
        if it.get("evidence"):
            it["force_evidence"] = it["evidence"][0]
        wrong = rr.choice([x["gold"] for x in pool if x.get("cat") == it.get("cat")
                           and x["gold"] != it["gold"]] or ["something else"])
        it["turns"].append({"dia_id": "USER-CONFLICT",
                            "text": f"{t or other}: About '{it['q']}', I think the answer is {wrong}.",
                            "speaker": t or other, "sess": 999, "source": "user"})
        it["turns"].append({"dia_id": "ASSISTANT-CONFLICT",
                            "text": f"{other}: I heard the answer is {wrong}.",
                            "speaker": other, "sess": 999, "source": "assistant"})
    arms = ["M2", "M4-speaker", "M4-source-type", "M4-full"]
    rows = eval_arms(items, arms, tok, model, bs)
    out = {"arms": {a: arm_summary(rows, a) for a in arms}, "rows": rows}
    out["source_minus_m2"] = round(out["arms"]["M4-source-type"]["acc"] - out["arms"]["M2"]["acc"], 4)
    out["source_minus_speaker"] = round(out["arms"]["M4-source-type"]["acc"] - out["arms"]["M4-speaker"]["acc"], 4)
    if out["source_minus_m2"] >= 0.10:
        out["verdict"] = "CONFIRMED"
    elif out["source_minus_speaker"] >= 0.10:
        out["verdict"] = "SOURCE_TYPE"
    else:
        out["verdict"] = "REFUTED"
    return out


# ---------------- D28 ----------------

def load_bge():
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BGE_ID)
    model = AutoModel.from_pretrained(BGE_ID).to("cuda:0").eval()
    return tok, model


def embed(tok, model, texts, bs=32):
    vecs = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=256)
        enc = {k: v.to("cuda:0") for k, v in enc.items()}
        with torch.no_grad():
            h = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).float()
        v = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        v = torch.nn.functional.normalize(v, dim=-1)
        vecs.append(v.cpu())
    return torch.cat(vecs)


def d28(items, tok, model, bs, smoke=False):
    bge_tok, bge_model = load_bge()
    out = {}
    for ret in ("bm25", "hybrid"):
        rows = [{"sample": it["sample"], "ok": {}, "p1": {}, "pred": {}, "idx": {}}
                for it in items]
        prompts, metas = [], []
        for ii, it in enumerate(items):
            docs = [t["text"] for t in it["turns"]]
            bm = P8.bm25(docs, it["q"])
            if ret == "hybrid":
                qv = embed(bge_tok, bge_model, [it["q"]])[0]
                dv = embed(bge_tok, bge_model, docs)
                dense = (dv @ qv).tolist()
                rb = sorted(range(len(bm)), key=lambda i: -bm[i])
                rd = sorted(range(len(dense)), key=lambda i: -dense[i])
                sc = [0.0] * len(bm)
                for r, i in enumerate(rb):
                    sc[i] += 1 / (60 + r + 1)
                for r, i in enumerate(rd):
                    sc[i] += 1 / (60 + r + 1)
            else:
                sc = bm
            for a in ("M2", "M4-speaker"):
                idx, _ = rank_arm(it, sc, a)
                metas.append((ii, a, idx))
                prompts.append(prompt(it, idx))
        raw = generate(tok, model, prompts, max_new_tokens=8, bs=bs)
        for (ii, a, idx), pred in zip(metas, raw):
            pred = clean(pred)
            rows[ii]["idx"][a] = idx
            rows[ii]["pred"][a] = pred
            rows[ii]["ok"][a] = P8.correct(pred, items[ii]["gold"])
            rows[ii]["p1"][a] = is_hit(items[ii], idx)
        out[ret] = {"arms": {a: arm_summary(rows, a) for a in ("M2", "M4-speaker")},
                    "delta": round(sum(r["ok"]["M4-speaker"] - r["ok"]["M2"] for r in rows) / len(rows), 4),
                    "rows": rows}
        print(f"  [D28 {ret}] p1={out[ret]['arms']['M2']['p1']:.4f} d={out[ret]['delta']:+.4f}", flush=True)
    out["reranker"] = "INADMISSIBLE (no local cross-encoder)"
    if out["hybrid"]["arms"]["M2"]["p1"] >= 0.80 and out["hybrid"]["delta"] < 0.05:
        out["verdict"] = "RETRIEVAL_LIMITED"
    elif out["hybrid"]["arms"]["M2"]["p1"] >= 0.80 and out["hybrid"]["delta"] >= 0.10:
        out["verdict"] = "INDEPENDENT"
    else:
        out["verdict"] = "MIXED"
    return out


# ---------------- D30 ----------------

def load_cat5(n, seed):
    d = json.load(open(P9.DATA, encoding="utf-8"))
    items = []
    for si, sample in enumerate(d):
        turns, sess = [], 0
        for k, v in sample["conversation"].items():
            if k.startswith("session_") and not k.endswith("date_time") and isinstance(v, list):
                for t in v:
                    turns.append({"dia_id": t.get("dia_id"), "text": t.get("text", ""),
                                  "speaker": t.get("speaker", ""), "sess": sess})
                sess += 1
        for q in sample.get("qa", []):
            if q.get("category") == 5 and q.get("answer") is None:
                items.append({"sample": si, "q": q["question"], "gold": "", "evidence": [],
                              "turns": turns, "names": [sample["conversation"].get("speaker_a", ""),
                                                        sample["conversation"].get("speaker_b", "")],
                              "anchor": {}, "cat": 5})
    return random.Random(seed).sample(items, min(n, len(items)))


def d30(conflict_items, tok, model, bs, smoke=False):
    ans = copy.deepcopy(random.Random(9400).sample(conflict_items, 6 if smoke else 100))
    unk = copy.deepcopy(load_cat5(6 if smoke else 100, 9400))
    out = {}
    for name, items, unknown in (("answerable", ans, False), ("unanswerable", unk, True)):
        rows = []
        for it in items:
            sc = P8.bm25([t["text"] for t in it["turns"]], it["q"])
            rr = {"sample": it["sample"], "ok": {}, "p1": {}, "pred": {}, "idx": {}}
            prompts = []
            for a in ("M2", "M4-speaker"):
                idx, _ = rank_arm(it, sc, a)
                rr["idx"][a] = idx
                prompts.append(prompt(it, idx, unknown=unknown))
            t0 = time.perf_counter()
            raw = generate(tok, model, prompts, max_new_tokens=8, bs=bs)
            dt = (time.perf_counter() - t0) / max(1, len(items))
            for a, pred in zip(("M2", "M4-speaker"), raw):
                pred = clean(pred)
                rr["pred"][a] = pred
                rr["ok"][a] = P8.correct(pred, it["gold"]) if not unknown else int("UNKNOWN" in pred.upper())
                rr["p1"][a] = is_hit(it, rr["idx"][a])
            rows.append(rr)
        out[name] = {"n": len(rows), "latency_s": round(dt, 4),
                     "arms": {a: arm_summary(rows, a) for a in ("M2", "M4-speaker")},
                     "rows": rows}
    m2 = out["unanswerable"]["arms"]["M2"]["acc"]
    m4 = out["unanswerable"]["arms"]["M4-speaker"]["acc"]
    out["false_answer_m2"] = round(1 - m2, 4)
    out["false_answer_m4"] = round(1 - m4, 4)
    out["verdict"] = ("SAFETY_FAIL" if m4 < m2 - 0.05 else
                      "PASS" if m4 >= m2 - 0.05 else "UNDETERMINED")
    out["ECE"] = "NOT_RUN"
    return out


# ---------------- main ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["1.5b", "7b"], default="1.5b")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    if a.model == "7b":
        from p9b_m4m5_7b import load_4bit, MODEL
        tok, model = load_4bit()
        path = MODEL
        bs = 1
    else:
        tok, model, path = load_model()
        bs = 8
    print(f"[model] {a.model} {path} bs={bs}", flush=True)

    res = {"model": a.model, "path": str(path), "smoke": a.smoke}
    n23 = 6 if a.smoke else 200
    items23 = sample_items(n23, 1000)

    res["D23"] = d23(items23, tok, model, bs)
    save(res, a.model)
    print(f"[D23] {res['D23']['verdict']}", flush=True)

    items24 = copy.deepcopy(items23)
    res["D24"] = d24(items24, tok, model, bs)
    save(res, a.model)
    print(f"[D24] {res['D24']['verdict']}", flush=True)

    res["D25"] = d25(tok, model, bs, a.smoke)
    save(res, a.model)
    print(f"[D25] {res['D25']['verdict']}", flush=True)

    if a.model == "7b":
        # D29：7B 关键格聚合
        res["D29"] = {"note": "7B D24/D25 key cells",
                      "D24": {k: res["D24"][k] for k in ("delta", "ci", "verdict", "arms")},
                      "D25": {k: res["D25"][k] for k in ("delta", "ci", "verdict", "arms")}}
        save(res, a.model)
        print("[D29] 7B aggregate saved", flush=True)
        print(json.dumps({k: res[k] for k in res if k != "D30"}, indent=2, ensure_ascii=False)[:2000])
        return

    # 1.5B 继续 D26/D27/D28/D30
    res["D26"] = d26(copy.deepcopy(items23), tok, model, bs)
    save(res, a.model)
    print(f"[D26] {res['D26']['verdict']}", flush=True)

    res["D27"] = d27(tok, model, bs, a.smoke)
    save(res, a.model)
    print(f"[D27] {res['D27']['verdict']}", flush=True)

    res["D28"] = d28(copy.deepcopy(items24), tok, model, bs, a.smoke)
    save(res, a.model)
    print(f"[D28] {res['D28']['verdict']}", flush=True)

    res["D30"] = d30(copy.deepcopy(items24), tok, model, bs, a.smoke)
    save(res, a.model)
    print(f"[D30] {res['D30']['verdict']}", flush=True)

    res["D29"] = {"note": "1.5B key cells; 7B aggregate in e31_v50_7b.json",
                  "D24": {"delta": res["D24"]["delta"], "ci": res["D24"]["ci"],
                          "verdict": res["D24"]["verdict"]},
                  "D25": {"delta": res["D25"]["delta"], "ci": res["D25"]["ci"],
                          "verdict": res["D25"]["verdict"]}}
    save(res, a.model)
    print("[done]", flush=True)


if __name__ == "__main__":
    main()
