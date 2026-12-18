"""D1 v1.5（Amendment 2）的独立 seal 与哈希链账本。

不改 prereg.py，也不改 amend.py：v1.2 与 v1.4 的链各自独立，v1.5 再开一条。
写独立文件：

    prereg/D1_v1.5_seal.json
    prereg/D1_v1.5_ledger.jsonl
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import prereg as P

ROOT = Path(__file__).resolve().parent.parent.parent  # 记忆架构/
PROTOCOL15 = ROOT / "ACRA_预注册_D1_v1.5_Amendment2.md"

SEAL15 = P.PREREG_DIR / "D1_v1.5_seal.json"
LEDGER15 = P.PREREG_DIR / "D1_v1.5_ledger.jsonl"

CODE15 = [Path(__file__).resolve().parent / "llm_task_v15.py"]

PRIOR = (
    "D1 确认性（n=200）、E1/E2/E3、P0 反排、MC-10 配对、P1 分解计数、"
    "H9 pilot（种子 0–19）全部已知；本版为记账，不含未见数据的预测。"
)


def _h(obj) -> str:
    s = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def payload() -> dict:
    return {
        "protocol": PROTOCOL15.name,
        "protocol_sha256": P.sha256_file(PROTOCOL15),
        "code_sha256": {p.name: P.sha256_file(p) for p in CODE15},
        "sealed_at_utc": P.utcnow(),
        "prior_data_seen": PRIOR,
        "alpha": P.ALPHA,
        "delta": P.DELTA,
        "n_boot": P.N_BOOT,
        "metric_version": "acc-v1",
        "model_revision": "local:98d2ff8cc47488d0",
        "top_k": getattr(P, "TOP_K", 2),
        "supersedes": "none（增量修订，不覆盖 v1.2 / v1.3 / v1.4）",
        "new_hypotheses": [],
        "withdrawn": ["D1-L4-H9"],
        "verdicts": {"D1-L4-H7": "INADMISSIBLE"},
    }


def seal15() -> dict:
    rec = payload()
    row = {"seq": 1, "kind": "seal_v1.5", "at": rec["sealed_at_utc"], "prev": "GENESIS", "payload": rec}
    row["hash"] = _h(row)
    SEAL15.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    LEDGER15.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    return rec


def verify15() -> tuple[bool, str]:
    if not SEAL15.exists() or not LEDGER15.exists():
        return False, "seal 或账本不存在"
    rec = json.loads(SEAL15.read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in LEDGER15.read_text(encoding="utf-8").splitlines() if x.strip()]

    prev = "GENESIS"
    for r in rows:
        body = {k: v for k, v in r.items() if k != "hash"}
        if body.get("prev") != prev:
            return False, "账本 prev 链断裂"
        if _h(body) != r["hash"]:
            return False, "账本行哈希不匹配"
        prev = r["hash"]

    if rows and rows[-1]["payload"] != rec:
        return False, "账本末行与 seal 不一致"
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
        print(json.dumps(seal15(), indent=2, ensure_ascii=False))
    elif cmd == "verify":
        ok, msg = verify15()
        print(("OK  " if ok else "FAIL ") + msg)
        raise SystemExit(0 if ok else 1)
    else:
        print(__doc__)
