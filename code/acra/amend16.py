"""D1 v1.6（Amendment 3）的独立 seal 与哈希链账本。不改 v1.2/v1.4/v1.5 的链。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import prereg as P

ROOT = Path(__file__).resolve().parent.parent.parent
PROTOCOL16 = ROOT / "ACRA_预注册_D1_v1.6_Amendment3.md"
SEAL16 = P.PREREG_DIR / "D1_v1.6_seal.json"
LEDGER16 = P.PREREG_DIR / "D1_v1.6_ledger.jsonl"
CODE16 = [ROOT / "acra_repro" / "p2_l1.py"]

PRIOR = (
    "D1、E1/E2/E3、P0 反排、MC-10 配对、P1 分解计数、H9 pilot、H6 结果全部已知；"
    "本版为记账，不新增假设。"
)


def _h(obj) -> str:
    s = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def payload() -> dict:
    return {
        "protocol": PROTOCOL16.name,
        "protocol_sha256": P.sha256_file(PROTOCOL16),
        "code_sha256": {p.name: P.sha256_file(p) for p in CODE16},
        "sealed_at_utc": P.utcnow(),
        "prior_data_seen": PRIOR,
        "alpha": P.ALPHA,
        "delta": P.DELTA,
        "n_boot": P.N_BOOT,
        "metric_version": "acc-v1",
        "model_revision": "local:98d2ff8cc47488d0",
        "top_k": getattr(P, "TOP_K", 2),
        "supersedes": "none（增量修订，不覆盖 v1.2 / v1.4 / v1.5）",
        "new_hypotheses": [],
        "verdicts": {"D1-L1-H6": "CONFIRMED"},
        "prediction": {"D1-L1-H6": {"prereg": "EQUIVALENT", "observed": "CONFIRMED"}},
        "revisions": ["命题 3 拆为 3a 污染占槽 / 3b 压缩不可答"],
    }


def seal16() -> dict:
    rec = payload()
    row = {"seq": 1, "kind": "seal_v1.6", "at": rec["sealed_at_utc"], "prev": "GENESIS", "payload": rec}
    row["hash"] = _h(row)
    SEAL16.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    LEDGER16.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    return rec


def verify16() -> tuple[bool, str]:
    if not SEAL16.exists() or not LEDGER16.exists():
        return False, "seal 或账本不存在"
    rec = json.loads(SEAL16.read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in LEDGER16.read_text(encoding="utf-8").splitlines() if x.strip()]
    prev = "GENESIS"
    for r in rows:
        body = {k: v for k, v in r.items() if k != "hash"}
        if body.get("prev") != prev or _h(body) != r["hash"]:
            return False, "账本链断裂"
        prev = r["hash"]
    if rows and rows[-1]["payload"] != rec:
        return False, "账本末行与 seal 不一致"
    if P.sha256_file(PROTOCOL16) != rec["protocol_sha256"]:
        return False, "协议哈希已变"
    for p in CODE16:
        if P.sha256_file(p) != rec["code_sha256"][p.name]:
            return False, f"代码哈希已变：{p.name}"
    return True, f"链完整（{len(rows)} 行），协议与代码哈希一致"


if __name__ == "__main__":
    import sys

    cmd = sys.argv[1] if len(sys.argv) > 1 else "seal"
    if cmd == "seal":
        print(json.dumps(seal16(), indent=2, ensure_ascii=False))
    elif cmd == "verify":
        ok, msg = verify16()
        print(("OK  " if ok else "FAIL ") + msg)
        raise SystemExit(0 if ok else 1)
