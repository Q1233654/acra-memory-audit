"""D1 v1.4（Amendment 1）的独立 seal 与哈希链账本。

为什么不改 prereg.py：prereg.py 的哈希已被 v1.2 的 seal 固定，改它会破坏
v1.2 的链完整性。本模块复用 prereg 的哈希与规范化实现，写独立文件：

    prereg/D1_v1.4_seal.json
    prereg/D1_v1.4_ledger.jsonl

v1.2 的 prereg/seal.json 与 prereg/ledger.jsonl 不受影响。
"""

from __future__ import annotations

import json
from pathlib import Path

from . import prereg as P

ROOT = Path(__file__).resolve().parent.parent.parent  # 记忆架构/
PROTOCOL14 = ROOT / "ACRA_预注册_D1_v1.4_Amendment1.md"

SEAL14 = P.PREREG_DIR / "D1_v1.4_seal.json"
LEDGER14 = P.PREREG_DIR / "D1_v1.4_ledger.jsonl"

CODE14 = [
    Path(__file__).resolve().parent / n
    for n in ("prereg.py", "llm_task.py", "llm_task_ext.py", "llm_ext.py")
]

# 诚实声明：v1.4 的设计是在看过 D1 确认性与 E1/E2/E3 结果之后写的。
# 其中 L4 明确是对已观测效应的解释性检验，不是事前预测。
PRIOR_DATA_SEEN = (
    "D1 确认性（n=200）与 E1/E2/E3（n=200）的全部结果已知；"
    "L4 为解释性检验，判定标准设为预测误差而非方向；"
    "L1/L2 为未跑过的新臂；L6 为稳健性复核。"
)


def _read() -> list[dict]:
    if not LEDGER14.exists():
        return []
    return [json.loads(l) for l in LEDGER14.read_text(encoding="utf-8").splitlines() if l.strip()]


def append14(kind: str, payload: dict) -> dict:
    rows = _read()
    prev = rows[-1]["hash"] if rows else "GENESIS"
    rec = {
        "seq": len(rows) + 1,
        "kind": kind,
        "at": P.utcnow(),
        "prev": prev,
        "payload": payload,
    }
    rec["hash"] = P.sha256_obj(rec)
    with LEDGER14.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def seal14() -> dict:
    if SEAL14.exists():
        return {"ok": False, "reason": "v1.4 已 seal，不可重封", "seal": json.loads(SEAL14.read_text(encoding="utf-8"))}
    if not PROTOCOL14.exists():
        return {"ok": False, "reason": f"协议文件不存在：{PROTOCOL14}"}
    missing = [str(p) for p in CODE14 if not p.exists()]
    if missing:
        return {"ok": False, "reason": f"代码文件缺失：{missing}"}

    rec = {
        "protocol": PROTOCOL14.name,
        "protocol_sha256": P.sha256_file(PROTOCOL14),
        "code_sha256": {p.name: P.sha256_file(p) for p in CODE14},
        "sealed_at_utc": P.utcnow(),
        "prior_data_seen": PRIOR_DATA_SEEN,
        "alpha": P.ALPHA,
        "delta": P.DELTA,
        "n_boot": P.N_BOOT,
        "metric_version": P._metric_version(),
        "model_revision": P._model_revision(),
        "top_k": P._top_k(),
        "supersedes": "none（增量修订，不覆盖 v1.2 / v1.3）",
        "new_hypotheses": ["D1-L1-H6", "D1-L4-H7", "D1-L2-H8"],
        "robustness_checks": ["L6（5 种子方向一致性）"],
    }
    P.PREREG_DIR.mkdir(parents=True, exist_ok=True)
    SEAL14.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    append14("seal_v1.4", rec)
    return {"ok": True, "seal": rec}


def verify14() -> tuple[bool, str]:
    rows = _read()
    if not rows:
        return False, "账本为空"
    prev = "GENESIS"
    for r in rows:
        if r["prev"] != prev:
            return False, f"seq {r['seq']} 的 prev 不匹配"
        body = {k: v for k, v in r.items() if k != "hash"}
        if P.sha256_obj(body) != r["hash"]:
            return False, f"seq {r['seq']} 哈希不符"
        prev = r["hash"]
    if not SEAL14.exists():
        return True, f"链完整（{len(rows)} 行），未 seal"
    rec = json.loads(SEAL14.read_text(encoding="utf-8"))
    if P.sha256_file(PROTOCOL14) != rec["protocol_sha256"]:
        return False, "协议哈希已变（seal 后改过协议）"
    for p in CODE14:
        if P.sha256_file(p) != rec["code_sha256"][p.name]:
            return False, f"代码哈希已变：{p.name}"
    return True, f"链完整（{len(rows)} 行），协议与代码哈希一致"


# ============ v1.5（Amendment 2）============

PROTOCOL15 = ROOT / "ACRA_预注册_D1_v1.5_Amendment2.md"
SEAL15 = P.PREREG_DIR / "D1_v1.5_seal.json"
LEDGER15 = P.PREREG_DIR / "D1_v1.5_ledger.jsonl"
CODE15 = CODE14

PRIOR_DATA_SEEN_15 = (
    "P1（D1-L4-H7）结果已知，含 p/c 分解与 L2/L5 的污染同现率；"
    "D1-L4-H9 未执行；L1（L2_clean）、L6（5 种子）、L2（7B）均未执行；"
    "v1.4 seal 后代码有偏离（加诊断字段，acc 逐位一致），本 seal 记录偏离后的哈希。"
)


def _read15() -> list[dict]:
    if not LEDGER15.exists():
        return []
    return [json.loads(l) for l in LEDGER15.read_text(encoding="utf-8").splitlines() if l.strip()]


def append15(kind: str, payload: dict) -> dict:
    rows = _read15()
    prev = rows[-1]["hash"] if rows else "GENESIS"
    rec = {"seq": len(rows) + 1, "kind": kind, "at": P.utcnow(), "prev": prev, "payload": payload}
    rec["hash"] = P.sha256_obj(rec)
    with LEDGER15.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def seal15() -> dict:
    if SEAL15.exists():
        return {"ok": False, "reason": "v1.5 已 seal，不可重封", "seal": json.loads(SEAL15.read_text(encoding="utf-8"))}
    if not PROTOCOL15.exists():
        return {"ok": False, "reason": f"协议文件不存在：{PROTOCOL15}"}
    missing = [str(p) for p in CODE15 if not p.exists()]
    if missing:
        return {"ok": False, "reason": f"代码文件缺失：{missing}"}

    rec = {
        "protocol": PROTOCOL15.name,
        "protocol_sha256": P.sha256_file(PROTOCOL15),
        "code_sha256": {p.name: P.sha256_file(p) for p in CODE15},
        "sealed_at_utc": P.utcnow(),
        "prior_data_seen": PRIOR_DATA_SEEN_15,
        "alpha": P.ALPHA,
        "delta": P.DELTA,
        "n_boot": P.N_BOOT,
        "metric_version": P._metric_version(),
        "model_revision": P._model_revision(),
        "top_k": P._top_k(),
        "supersedes": "none（增量修订，不覆盖 v1.2 / v1.3 / v1.4）",
        "new_hypotheses": ["D1-L4-H9"],
        "registered_verdicts": {"D1-L4-H7": "CONFIRMED（附：检验近乎同义反复，不构成实质支持）"},
        "deviation": "v1.4 seal 后修改 llm_task.py / llm_task_ext.py / llm_ext.py（仅加诊断字段与 --tag），verify14 现报代码哈希已变，属预期",
    }
    P.PREREG_DIR.mkdir(parents=True, exist_ok=True)
    SEAL15.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    append15("seal_v1.5", rec)
    return {"ok": True, "seal": rec}


def verify15() -> tuple[bool, str]:
    rows = _read15()
    if not rows:
        return False, "账本为空"
    prev = "GENESIS"
    for r in rows:
        if r["prev"] != prev:
            return False, f"seq {r['seq']} 的 prev 不匹配"
        body = {k: v for k, v in r.items() if k != "hash"}
        if P.sha256_obj(body) != r["hash"]:
            return False, f"seq {r['seq']} 哈希不符"
        prev = r["hash"]
    if not SEAL15.exists():
        return True, f"链完整（{len(rows)} 行），未 seal"
    rec = json.loads(SEAL15.read_text(encoding="utf-8"))
    if P.sha256_file(PROTOCOL15) != rec["protocol_sha256"]:
        return False, "协议哈希已变（seal 后改过协议）"
    for p in CODE15:
        if P.sha256_file(p) != rec["code_sha256"][p.name]:
            return False, f"代码哈希已变：{p.name}"
    return True, f"链完整（{len(rows)} 行），协议与代码哈希一致"


if __name__ == "__main__":
    import sys

    cmd = sys.argv[1] if len(sys.argv) > 1 else "seal"
    if cmd == "seal":
        print(json.dumps(seal14(), indent=2, ensure_ascii=False))
    elif cmd == "verify":
        ok, msg = verify14()
        print(("OK  " if ok else "FAIL ") + msg)
        raise SystemExit(0 if ok else 1)
    elif cmd == "seal15":
        print(json.dumps(seal15(), indent=2, ensure_ascii=False))
    elif cmd == "verify15":
        ok, msg = verify15()
        print(("OK  " if ok else "FAIL ") + msg)
        raise SystemExit(0 if ok else 1)
    else:
        print(__doc__)
