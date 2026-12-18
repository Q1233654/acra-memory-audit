"""六态判定器：运行可受理性 + 假设判定。

协议：ACRA_预注册_D9_v1.0.md。新实验必须在写 JSON 前调用本模块。
"""
from __future__ import annotations

SIX = ["CONFIRMED", "PARTIAL", "REFUTED", "UNDETERMINED", "INADMISSIBLE", "NOT_RUN"]


def judge_run(p=None, parse_rate=None, empty_rate=None, batch_artifact=False) -> dict:
    reasons = []
    if p is not None and (p >= 0.95 or p <= 0.05):
        reasons.append("metric floor/ceiling")
    if parse_rate is not None and parse_rate < 0.80:
        reasons.append("parse failure")
    if empty_rate is not None and empty_rate > 0.05:
        reasons.append("empty output")
    if batch_artifact:
        reasons.append("batch generation artifact")
    return {"verdict": "INADMISSIBLE" if reasons else "ADMISSIBLE", "reasons": reasons}


def judge_hypothesis(effect, ci, direction=">", partial=0.02,
                     run_verdict="ADMISSIBLE") -> str:
    if run_verdict == "INADMISSIBLE":
        return "INADMISSIBLE"
    lo, hi = ci
    if direction == ">":
        if effect < 0:
            return "REFUTED"
        if lo > 0:
            return "CONFIRMED"
        return "PARTIAL" if abs(effect) >= partial else "UNDETERMINED"
    if direction == "<":
        if effect > 0:
            return "REFUTED"
        if hi < 0:
            return "CONFIRMED"
        return "PARTIAL" if abs(effect) >= partial else "UNDETERMINED"
    raise ValueError(f"unknown direction: {direction}")


def judge_all(run: dict, hypotheses: list[dict]) -> dict:
    """对一份运行及其假设批量判定。hypotheses: [{name, effect, ci, direction}]"""
    rv = judge_run(**run)
    out = {"run": rv, "hypotheses": {}}
    for h in hypotheses:
        out["hypotheses"][h["name"]] = judge_hypothesis(
            h["effect"], h["ci"], h.get("direction", ">"),
            h.get("partial", 0.02), rv["verdict"])
    return out
