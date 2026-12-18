"""预注册账本、注册门、等价检验与六态判定。

对应 `ACRA_预注册_D1_v1.2_协议.md`：
  §0    注册元信息        -> seal / verify
  §7.1  配对 bootstrap    -> paired_bootstrap
  §7.3  TOST 等价检验     -> tost
  §7.4  六态判定          -> verdict
  §9.2  注册门 G1-G6      -> gate
  附录A 哈希链账本        -> append / verify

只用标准库。随机源统一 random.Random(seed)，保证可复现。
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

PREREG_DIR = Path(__file__).resolve().parent.parent / "prereg"
LEDGER = PREREG_DIR / "ledger.jsonl"
SEAL = PREREG_DIR / "seal.json"

ALPHA = 0.05
DELTA = 0.05          # 等价界，5 个百分点
N_BOOT = 10_000
PILOT_SEEDS = frozenset(range(0, 20))
CONFIRM_SEEDS = tuple(1000 + i for i in range(200))


# ---------------------------------------------------------------- 基础设施

def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(Path(p).read_bytes())


def sha256_obj(obj) -> str:
    return sha256_bytes(canonical(obj))


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or "no-git"
    except Exception:
        return "no-git"


# ---------------------------------------------------------------- 哈希链账本

def _read_ledger() -> list[dict]:
    if not LEDGER.exists():
        return []
    return [json.loads(line) for line in LEDGER.read_text(encoding="utf-8").splitlines() if line.strip()]


def append(kind: str, payload: dict) -> dict:
    """追加一条记录。hash = sha256(canonical({seq,kind,at,payload}) + prev)。"""
    PREREG_DIR.mkdir(parents=True, exist_ok=True)
    rows = _read_ledger()
    seq = len(rows)
    prev = rows[-1]["hash"] if rows else "genesis"
    body = {"seq": seq, "kind": kind, "at": utcnow(), "payload": payload}
    h = sha256_bytes(canonical(body) + prev.encode())
    rec = {**body, "prev": prev, "hash": h}
    with LEDGER.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def verify() -> tuple[bool, str]:
    """逐行重算哈希链。返回 (ok, 说明)。"""
    rows = _read_ledger()
    if not rows:
        return False, "账本为空"
    prev = "genesis"
    for i, r in enumerate(rows):
        body = {"seq": r["seq"], "kind": r["kind"], "at": r["at"], "payload": r["payload"]}
        want = sha256_bytes(canonical(body) + prev.encode())
        if r.get("prev") != prev:
            return False, f"第 {i} 行 prev 失配"
        if r.get("hash") != want:
            return False, f"第 {i} 行 hash 失配（内容被改）"
        prev = r["hash"]
    return True, f"{len(rows)} 行全部通过"


def ledger_kind(kind: str) -> list[dict]:
    return [r for r in _read_ledger() if r["kind"] == kind]


# ---------------------------------------------------------------- 注册与门

PROTOCOL = Path(__file__).resolve().parent.parent.parent / "ACRA_预注册_D1_v1.2_协议.md"
MODEL_DIR = Path(__file__).resolve().parent.parent.parent / "models" / "Qwen2.5-1.5B-Instruct"
CODE_FILES = [
    Path(__file__).resolve().parent / "prereg.py",
    Path(__file__).resolve().parent / "llm_task.py",
    Path(__file__).resolve().parent / "llm_mve.py",
]


def _metric_version() -> str:
    try:
        from acra.llm_task import METRIC_VERSION
        return METRIC_VERSION
    except Exception:
        return "unknown"


def _top_k() -> int | None:
    try:
        from acra.llm_task import TOP_K
        return TOP_K
    except Exception:
        return None


def _model_revision() -> str:
    """优先用 HF 的 _commit_hash；本地权重则用 config.json 的哈希前 16 位。"""
    cfg = MODEL_DIR / "config.json"
    if not cfg.exists():
        return "unknown"
    try:
        d = json.loads(cfg.read_text(encoding="utf-8"))
        if d.get("_commit_hash"):
            return str(d["_commit_hash"])
    except Exception:
        pass
    return "local:" + sha256_file(cfg)[:16]


def seal(prior_data_seen: str = "P-a..P-e 全部 pilot 结果已知；详见协议 §2") -> dict:
    """冻结协议与代码。已 seal 过则拒绝重写（必须走 amendment）。"""
    if SEAL.exists():
        old = json.loads(SEAL.read_text(encoding="utf-8"))
        return {"ok": False, "reason": "已 seal，不可重封（见协议 §11）", "seal": old}

    if not PROTOCOL.exists():
        return {"ok": False, "reason": f"协议文件不存在：{PROTOCOL}"}

    missing = [str(p) for p in CODE_FILES if not p.exists()]
    if missing:
        return {"ok": False, "reason": f"代码文件缺失：{missing}"}

    rec = {
        "protocol_sha256": sha256_file(PROTOCOL),
        "code_sha256": {p.name: sha256_file(p) for p in CODE_FILES},
        "git_commit": git_commit(),
        "sealed_at_utc": utcnow(),
        "seeds_sha256": sha256_obj(list(CONFIRM_SEEDS)),
        "n_confirm_seeds": len(CONFIRM_SEEDS),
        "prior_data_seen": prior_data_seen,
        "alpha": ALPHA, "delta": DELTA, "n_boot": N_BOOT,
        "metric_version": _metric_version(),
        "model_revision": _model_revision(),
        "top_k": _top_k(),
    }
    PREREG_DIR.mkdir(parents=True, exist_ok=True)
    SEAL.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    append("seal", rec)
    return {"ok": True, "seal": rec}


def gate() -> dict:
    """G1-G6。返回 {gate: (pass, note)}。"""
    if not SEAL.exists():
        return {"_": (False, "未 seal，无门可跑")}
    seal_rec = json.loads(SEAL.read_text(encoding="utf-8"))
    rows = _read_ledger()
    seal_seq = next((r["seq"] for r in rows if r["kind"] == "seal"), None)
    res: dict[str, tuple[bool, str]] = {}

    # G1 种子充分且与 pilot 无交集
    overlap = set(CONFIRM_SEEDS) & PILOT_SEEDS
    res["G1"] = (len(CONFIRM_SEEDS) >= 200 and not overlap,
                 f"n={len(CONFIRM_SEEDS)}，与 pilot 交集={len(overlap)}")

    # G2 对照存在（臂表由 llm_task 提供）
    try:
        from acra.llm_task import ARMS
        need = {"L0", "oracle"}
        res["G2"] = (need <= set(ARMS), f"臂表={sorted(ARMS)}")
    except Exception as e:  # pragma: no cover
        res["G2"] = (False, f"无法导入臂表：{e}")

    # G3 指标未变（含检索返回条数 k，它同样是判据的一部分）
    mv, tk = _metric_version(), _top_k()
    res["G3"] = (mv == seal_rec.get("metric_version") and tk == seal_rec.get("top_k"),
                 f"now metric={mv} k={tk} / seal metric={seal_rec.get('metric_version')} k={seal_rec.get('top_k')}")

    # G4 注册前无运行
    runs = [r for r in rows if r["kind"] == "run" and r["payload"].get("confirmatory")]
    early = [r["seq"] for r in runs if seal_seq is not None and r["seq"] < seal_seq]
    res["G4"] = (not early, f"确认性 run {len(runs)} 条，注册前 {len(early)} 条")

    # G5 代码未变
    now = {p.name: sha256_file(p) for p in CODE_FILES if p.exists()}
    res["G5"] = (now == seal_rec["code_sha256"],
                 "一致" if now == seal_rec["code_sha256"] else f"不一致：{set(now) ^ set(seal_rec['code_sha256'])}")

    # G6 模型版本锁定
    rev_now, rev_seal = _model_revision(), seal_rec.get("model_revision")
    res["G6"] = (bool(rev_seal) and rev_now == rev_seal,
                 f"now={rev_now} seal={rev_seal}")

    ok = all(v[0] for v in res.values())
    append("gate", {"all_pass": ok, "detail": {k: {"pass": v[0], "note": v[1]} for k, v in res.items()}})
    return res


# ---------------------------------------------------------------- 统计

def paired_bootstrap(diffs: list[float], n_boot: int = N_BOOT, seed: int = 20261210) -> dict:
    """配对差值数组的 bootstrap 分布与 95% percentile CI。"""
    n = len(diffs)
    if n == 0:
        return {"mean": 0.0, "lo": 0.0, "hi": 0.0, "boot": [], "n": 0}
    rng = random.Random(seed)
    mean = sum(diffs) / n
    boot = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot.append(s / n)
    boot.sort()
    lo = boot[int(0.025 * n_boot)]
    hi = boot[min(n_boot - 1, int(0.975 * n_boot))]
    return {"mean": mean, "lo": lo, "hi": hi, "boot": boot, "n": n}


def tost(diffs: list[float], delta: float = DELTA, n_boot: int = N_BOOT, seed: int = 20261210) -> dict:
    """TOST：两个单侧 bootstrap 检验。两者 p<alpha 才算 EQUIVALENT。"""
    b = paired_bootstrap(diffs, n_boot, seed)
    boot = b["boot"]
    if not boot:
        return {"p_lower": 1.0, "p_upper": 1.0, "equivalent": False, **b}
    # H0_1: delta <= -Delta  -> p = P(boot_mean <= -Delta)
    p_lower = sum(1 for x in boot if x <= -delta) / len(boot)
    # H0_2: delta >= +Delta  -> p = P(boot_mean >= +Delta)
    p_upper = sum(1 for x in boot if x >= delta) / len(boot)
    return {"p_lower": p_lower, "p_upper": p_upper,
            "equivalent": (p_lower < ALPHA and p_upper < ALPHA), **b}


def holm(pvals: list[float], alpha: float = ALPHA) -> list[bool]:
    """Holm-Bonferroni。返回与输入同序的拒绝标志。"""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    rej = [False] * m
    for rank, i in enumerate(order):
        if pvals[i] <= alpha / (m - rank):
            rej[i] = True
        else:
            break
    return rej


def bootstrap_p_one_sided(diffs: list[float], direction: str,
                          n_boot: int = N_BOOT, seed: int = 20261210) -> float:
    """单侧 bootstrap p 值：H0: diff <= 0 (direction='>') 或 diff >= 0 ('<')。"""
    b = paired_bootstrap(diffs, n_boot, seed)
    boot = b["boot"]
    if not boot:
        return 1.0
    if direction == ">":
        return sum(1 for x in boot if x <= 0) / len(boot)
    return sum(1 for x in boot if x >= 0) / len(boot)


# ---------------------------------------------------------------- 六态判定

def verdict(diff: float, lo: float, hi: float, direction: str,
            equivalent: bool, admissible: bool = True, deviated: bool = False,
            delta: float = DELTA) -> str:
    """协议 §7.4。

    CONFIRMED   方向符合且 CI 整体超出 +Delta（或 -Delta）
    REFUTED     方向相反且 CI 整体超出 -Delta（或 +Delta）
    EQUIVALENT  TOST 通过
    INCONCLUSIVE 其余
    INADMISSIBLE 硬门失败（优先于一切）
    DEVIATED    执行偏离（次优先）
    """
    if not admissible:
        return "INADMISSIBLE"
    if deviated:
        return "DEVIATED"
    if direction == ">":
        if lo > delta:
            return "CONFIRMED"
        if hi < -delta:
            return "REFUTED"
    else:  # "<"
        if hi < -delta:
            return "CONFIRMED"
        if lo > delta:
            return "REFUTED"
    if equivalent:
        return "EQUIVALENT"
    return "INCONCLUSIVE"


def judge(hyp: str, diffs: list[float], direction: str,
          admissible: bool = True, deviated: bool = False) -> dict:
    """一步到位：bootstrap CI + TOST + 六态。"""
    b = paired_bootstrap(diffs)
    t = tost(diffs)
    p = bootstrap_p_one_sided(diffs, direction)
    v = verdict(b["mean"], b["lo"], b["hi"], direction, t["equivalent"], admissible, deviated)
    out = {
        "hyp": hyp, "direction": direction, "n": b["n"],
        "diff": round(b["mean"], 4), "ci95": [round(b["lo"], 4), round(b["hi"], 4)],
        "p_one_sided": round(p, 5),
        "tost": {"p_lower": round(t["p_lower"], 5), "p_upper": round(t["p_upper"], 5),
                 "equivalent": t["equivalent"]},
        "verdict": v,
    }
    append("verdict", out)
    return out


# ---------------------------------------------------------------- CLI

def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "status"

    if cmd == "seal":
        r = seal()
        print(json.dumps(r, indent=2, ensure_ascii=False))
        return 0 if r["ok"] else 1

    if cmd == "gate":
        r = gate()
        for k, (ok, note) in r.items():
            print(f"{k}: {'PASS' if ok else 'FAIL'}  {note}")
        return 0 if all(v[0] for v in r.values()) else 1

    if cmd == "verify":
        ok, msg = verify()
        print(("OK  " if ok else "FAIL ") + msg)
        return 0 if ok else 1

    if cmd == "show":
        for r in _read_ledger():
            print(f"{r['seq']:>3} {r['kind']:<8} {r['at']}  {json.dumps(r['payload'], ensure_ascii=False)[:100]}")
        return 0

    if cmd == "status":
        print("seal:", SEAL.exists())
        print("ledger rows:", len(_read_ledger()))
        ok, msg = verify()
        print("chain:", msg)
        return 0

    if cmd == "selftest":
        d = [0.1] * 100 + [-0.02] * 100
        print(json.dumps(judge("selftest", d, ">"), indent=2, ensure_ascii=False))
        print("holm:", holm([0.001, 0.02, 0.04, 0.5]))
        return 0

    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
