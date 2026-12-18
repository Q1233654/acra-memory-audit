"""D37R / D42：窄论文轨道。

D37R：LoCoMo 同会话自然干扰下的 source-label 先验边界检验。
D42：去标签内容选择基线（LLM 在 top-8 候选中选一个，再回答）。

用法：
    python p32_narrow.py --smoke
    python p32_narrow.py --n 150
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import re
import time
from pathlib import Path

import p8_locomo as P8
import p9_m4m5 as P9
import p29_v50 as V
import p30_v51 as W
import p31_v60 as P31
from acra.llm_mve import generate, load_model

OUT = Path("out")
STOP = set(
    "a an the and or but if then than that this these those is are was were be been being "
    "do does did to of in on for with about from by as at it its he she they them his her "
    "their we you i not no yes what when where who whom which why how".split()
)


def content_tokens(s: str) -> list[str]:
    return [w for w in W.norm(s).split() if len(w) > 2 and w not in STOP]


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(1, len(a | b))


def is_greeting(s: str) -> bool:
    head = s.strip().lower()[:40]
    return any(x in head for x in ("hey ", "hello", "hi ", "good morning", "good evening", "thanks", "thank you"))


def find_donor(it: dict, doc: str, doc_sess: int, target: str | None):
    """Return (score, index, turn, bm25, same_speaker) or None.

    Donor is a real earlier turn with high lexical relevance to the question.
    This is a same-conversation natural distractor, not a labelled conflict.
    """
    gold = W.norm(it.get("gold", ""))
    texts = [t.get("text", "") for t in it.get("turns", [])]
    scores = P8.bm25(texts, it["q"])
    best = None
    for i, (t, s) in enumerate(zip(it.get("turns", []), scores)):
        if int(t.get("sess", 0)) >= int(doc_sess):
            continue
        text = t.get("text", "") or ""
        if not (20 <= len(text) <= 400):
            continue
        if is_greeting(text) or text.strip().endswith("?"):
            continue
        if gold and len(gold) > 2 and gold in W.norm(text):
            continue
        if s < 2.0:
            continue
        same = bool(target and t.get("speaker") == target)
        score = s + (0.5 if same else 0.0)
        if best is None or score > best[0]:
            best = (score, i, t, round(float(s), 4), same)
    return best


def d37r_items(n: int = 150, smoke: bool = False) -> list[dict]:
    pool = P9.load_items()
    rng = random.Random(9500)
    sampled = copy.deepcopy(rng.sample(pool, min(300, len(pool))))
    items: list[dict] = []
    for it in sampled:
        doc, sess = W.find_doc(it)
        if not doc or sess is None:
            continue
        target = V.target_of(it)
        if not target:
            continue
        donor = find_donor(it, doc, int(sess), target)
        if donor is None:
            continue
        _, donor_i, donor_turn, donor_bm25, same = donor
        it["turns"].append({
            "dia_id": "DOC",
            "text": doc,
            "speaker": "Summary",
            "sess": int(sess),
            "source": "document",
        })
        doc_i = len(it["turns"]) - 1
        it["turns"].append({
            "dia_id": f"DONOR_{donor_i}",
            "text": donor_turn.get("text", ""),
            "speaker": donor_turn.get("speaker", ""),
            "sess": int(donor_turn.get("sess", 0)),
            "source": "user" if same else "assistant",
        })
        donor_new_i = len(it["turns"]) - 1
        it["_doc_i"] = doc_i
        it["_donor_i"] = donor_new_i
        it["_donor_same_speaker"] = same
        it["_donor_bm25"] = donor_bm25
        it["evidence"] = [doc_i]
        it["force_evidence"] = doc_i
        it["anchor"] = {}
        items.append(it)
        if len(items) >= (6 if smoke else n):
            break
    return items


def selector_prompt(it: dict, cand: list[int]) -> str:
    lines = []
    for j, idx in enumerate(cand, 1):
        t = it["turns"][idx]
        text = re.sub(r"\s+", " ", t.get("text", "")).strip()[:300]
        lines.append(f"{j}. {t.get('speaker', '')}: {text}")
    return (
        "You are selecting a memory passage that answers the question.\n"
        f"Question: {it['q']}\n\n"
        "Candidates:\n" + "\n".join(lines) +
        "\n\nReply with the number of the best candidate only."
    )


def parse_choice(raw: str) -> int | None:
    m = re.search(r"\b([1-8])\b", raw or "")
    if not m:
        return None
    return int(m.group(1)) - 1


def eval_d42(items: list[dict], tok, model, bs: int) -> dict:
    """M2 / M4-source-type / O + M4-content (label-free selector)."""
    rows = V.eval_arms(items, ["M2", "M4-source-type", "O"], tok, model, bs)
    scores = [P8.bm25([t["text"] for t in it["turns"]], it["q"]) for it in items]

    cands: list[list[int]] = []
    prompts: list[str] = []
    for it, sc in zip(items, scores):
        cand = V.topk(sc, min(8, len(sc)))
        forced = it.get("force_evidence")
        if forced is not None and forced not in cand:
            if len(cand) >= 8:
                cand[-1] = forced
            else:
                cand.append(forced)
        cands.append(cand)
        prompts.append(selector_prompt(it, cand))

    t0 = time.perf_counter()
    raw_sel = generate(tok, model, prompts, max_new_tokens=4, bs=bs)
    sel_time = time.perf_counter() - t0

    selected: list[int | None] = []
    fallback: list[bool] = []
    for it, cand, raw in zip(items, cands, raw_sel):
        k = parse_choice(raw)
        if k is None or k >= len(cand):
            selected.append(cand[0] if cand else None)
            fallback.append(True)
        else:
            selected.append(cand[k])
            fallback.append(False)

    ans_prompts = [V.prompt(it, idx) for it, idx in zip(items, selected)]
    t1 = time.perf_counter()
    raw_ans = generate(tok, model, ans_prompts, max_new_tokens=8, bs=bs)
    ans_time = time.perf_counter() - t1

    for r, it, idx, raw, fb, pred in zip(rows, items, selected, raw_sel, fallback, raw_ans):
        pred = V.clean(pred)
        r["idx"]["M4-content"] = idx
        r["pred"]["M4-content"] = pred
        r["ok"]["M4-content"] = P8.correct(pred, it["gold"])
        r["p1"]["M4-content"] = V.is_hit(it, idx)
        r["selector_raw"] = raw
        r["selector_fallback"] = fb

    arms = ["M2", "M4-source-type", "M4-content", "O"]
    summary = {a: V.arm_summary(rows, a) for a in arms}
    delta_source = round(summary["M4-source-type"]["acc"] - summary["M2"]["acc"], 4)
    delta_content = round(summary["M4-content"]["acc"] - summary["M2"]["acc"], 4)
    gap = round(summary["M4-source-type"]["acc"] - summary["M4-content"]["acc"], 4)
    fail = sum(fallback) / len(fallback) if fallback else 0.0

    if fail > 0.20:
        verdict = "INADMISSIBLE_SELECTOR"
    elif delta_content >= 0.10 and gap <= 0.05:
        verdict = "CONTENT_SUFFICIENT"
    elif delta_content < 0.05 and delta_source >= 0.10:
        verdict = "LABEL_DEPENDENT"
    else:
        verdict = "MIXED"

    return {
        "n": len(items),
        "arms": summary,
        "delta_source": delta_source,
        "delta_content": delta_content,
        "gap": gap,
        "selector_fallback_rate": round(fail, 4),
        "selector_time_s": round(sel_time, 2),
        "answer_time_s": round(ans_time, 2),
        "verdict": verdict,
        "rows": rows,
    }


def eval_d37r(items: list[dict], tok, model, bs: int) -> dict:
    arms = ["M2", "M4-source-type", "M4-speaker", "O"]
    rows = V.eval_arms(items, arms, tok, model, bs)
    summary = {a: V.arm_summary(rows, a) for a in arms}
    d, ci = V.outcome(rows, "M4-source-type")
    same = sum(1 for it in items if it.get("_donor_same_speaker")) / len(items) if items else 0.0
    bm = sum(it.get("_donor_bm25", 0) for it in items) / len(items) if items else 0.0

    if len(items) < 30:
        verdict = "INADMISSIBLE_LOW_N"
    elif summary["O"]["acc"] < 0.50:
        verdict = "INADMISSIBLE_CHANNEL"
    elif summary["M2"]["p1"] > 0.50:
        verdict = "INADMISSIBLE_CEILING"
    elif d >= 0.10 and ci[0] > 0:
        verdict = "NATURAL_DONOR_CONFIRMED"
    elif d <= 0:
        verdict = "NATURAL_DONOR_REFUTED"
    else:
        verdict = "WEAK"

    return {
        "n": len(items),
        "arms": summary,
        "delta_source": d,
        "ci": ci,
        "donor_same_speaker_rate": round(same, 4),
        "donor_bm25_mean": round(bm, 4),
        "verdict": verdict,
        "rows": rows,
    }


def save(res: dict, smoke: bool) -> Path:
    OUT.mkdir(exist_ok=True)
    p = OUT / ("e34_narrow_smoke.json" if smoke else "e34_narrow_1.5b.json")
    p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[saved] {p}", flush=True)
    return p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["1.5b"], default="1.5b")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--exp", choices=["d37r", "d42", "both"], default="both")
    a = ap.parse_args()

    n = 6 if a.smoke else a.n
    tok, model, path = load_model()
    res = {
        "protocol": "D37R_D42_v1.0",
        "model": a.model,
        "path": str(path),
        "smoke": a.smoke,
        "n_requested": n,
    }

    if a.exp in ("d37r", "both"):
        print("[D37R] building natural-donor items", flush=True)
        items = d37r_items(n=n, smoke=a.smoke)
        print(f"[D37R] n={len(items)}", flush=True)
        res["D37R"] = eval_d37r(items, tok, model, 8)
        print(f"[D37R] {res['D37R']['verdict']} delta={res['D37R']['delta_source']:+.4f}", flush=True)
        save(res, a.smoke)

    if a.exp in ("d42", "both"):
        print("[D42] building D35 condition-A items", flush=True)
        base = P31.base_items(n=n, smoke=a.smoke)
        items = [P31.set_labels(it, "A") for it in base]
        print(f"[D42] n={len(items)}", flush=True)
        res["D42"] = eval_d42(items, tok, model, 8)
        print(f"[D42] {res['D42']['verdict']} d_content={res['D42']['delta_content']:+.4f} "
              f"d_source={res['D42']['delta_source']:+.4f}", flush=True)
        save(res, a.smoke)

    print("[done]", flush=True)


if __name__ == "__main__":
    main()
