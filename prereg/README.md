# 预注册封存记录

本目录是 ACRA 实验的预注册（pre-registration）与封存记录，共 95 个文件：

- `*_seal.json`（50 个）：单个预注册的封存件，记录协议 ID、封存时间、协议文件哈希、代码文件哈希、数据与模型描述。
- `*_ledger.jsonl`（43 个）+ `ledger.jsonl`：哈希链账本，按 `seq` 顺序追加运行与判定记录。
- `seal.json`：早期通用封存件。
- `protocols/`（53 个）：预注册协议正文 `ACRA_预注册_*.md`，以及被 D43 封存件引用的 `ACRA_D43_分析修正_v1.0.1.md`。

## 封存件字段

```json
{
  "protocol_id": "D44_7B_D37N_D43_v1.0",
  "sealed_at_utc": "2026-12-14T13:36:28.611030+00:00",
  "protocol_path": "prereg/protocols/ACRA_预注册_D44_7B_D37N_D43_v1.0.md",
  "protocol_sha256": "32f85e69d81dc81b381423dc99542ec6cd1d4b21b5ec73109d4e6bc20e678986",
  "code_path": "code/p40_d37n_v11_7b.py",
  "code_sha256": "9f3e914c2c55734647446bf65a92f07581935d18750c161cd9728afcfea6effe",
  "data": "LongMemEval oracle knowledge-update; D37N v1.1 gold-turn set",
  "model": "Qwen2.5-7B-Instruct nf4-4bit"
}
```

`protocol_sha256` 是协议 md 文件全字节的 SHA-256。8 个带 `protocol_path` 的封存件，其 `protocol_sha256` 与 `protocols/` 下当前文件**逐一核对全部一致**——协议正文自封存后未改动。

早期批次（D1–D35 的大部分）的封存件只有 `protocol_id` 与 `sealed_at_utc`，没有路径与哈希字段。

## 账本哈希链

`ledger.jsonl` 每行是一条记录，哈希算法（见 `code/acra/prereg.py` 的 `append`）：

```python
body = {"seq": seq, "kind": kind, "at": utcnow(), "payload": payload}
canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
hash = sha256(canonical.encode() + prev.encode())
```

`prev` 指向前一行的 `hash`，首行 `prev = "genesis"`。

## 路径脱敏，以及它对哈希链的影响

发布前对 13 个文件中的本机绝对路径做了替换（3 个 `out/*.json` 的 `path`，10 个 `prereg/*` 的 `protocol_path` / `code_path` / `data_path` / `payload.model`）：

| 原值前缀 | 替换为 |
| --- | --- |
| `…\acra_repro\data\` | `data/` |
| `…\acra_repro\` | `code/` |
| `…\models\` | `models/` |
| `…\记忆架构\`（协议 md） | `prereg/protocols/` |

**代价必须说清楚：** `payload.model` 参与了哈希计算，因此替换后**用发布版账本重算 `hash` 会与原值不符，链在技术上不可外部重放**。`hash` 与 `prev` 字段保留的是脱敏前原值，没有伪造重算。

原始未脱敏账本保留在作者本地，未公开。本仓库的预注册证据强度因此依赖两点：`protocols/` 下协议正文的 `protocol_sha256` 可验证；以及本仓库 git 提交时间戳。**不应把这里的 `hash` 字段当作第三方可验证的时间戳证明。**

## `code_sha256` 失配（3 个）

为公开发布所做的模型路径改写（见 `code/README.md`）改变了 3 个脚本的字节，因此 3 个封存件的 `code_sha256` 与当前文件不一致。我们没有回写这些哈希。

| 封存件 | 脚本 | 封存时 `code_sha256` | 当前 `code_sha256` |
| --- | --- | --- | --- |
| `D37N_v1.1_seal.json` | `p38_d37n_v11.py` | `8b01c59515b6bd991f09a6dad5b955b74615b1c685980e50908065b5cac80d44` | `d51143ea8d636bee5d938e4e7b0719e47798dcd8367465e0578b8f2d3f453eb1` |
| `D43_v1.0_seal.json` | `p38_d37n_v11.py` | `8b01c59515b6bd991f09a6dad5b955b74615b1c685980e50908065b5cac80d44` | `d51143ea8d636bee5d938e4e7b0719e47798dcd8367465e0578b8f2d3f453eb1` |
| `D45_v1.0_seal.json` | `p45_nolabel.py` | `307c68fdea04cb4426112171e6946f8ad5527f1fba5bac9d13c5c478673e31f1` | `2fa9f6fb7a326ca47c812e8b1edf5dcb084b93e9ad91cdc4f2cc0a960dc7b9e9` |

改动内容见 `code/README.md` 的「已做的路径改写」一节：只改模型路径解析，不涉及计算逻辑、模型权重、解码参数或数据划分。

## 协议正文里的 `acra_repro/` 路径

`protocols/` 下的协议正文是**封存原文，未做任何路径改写**——改写会破坏 `protocol_sha256`，等于篡改预注册。这些正文里出现的 `acra_repro/...` 是原始实验目录名，在本仓库中的对应关系是：

| 协议正文写法 | 本仓库位置 |
| --- | --- |
| `acra_repro/xxx.py` | `code/xxx.py` |
| `acra_repro/out/xxx.json` | `out/xxx.json` |
| `acra_repro/prereg/xxx.json` | `prereg/xxx.json` |
| `acra_repro/data/xxx.json` | `data/xxx.json`（需自行下载，见 `data/README.md`） |
| `acra_repro/acra/xxx.py` | `code/acra/xxx.py` |

另有部分协议引用的脚本（如 `p28_v40.py`、`p6_intent.py`、`p7_translate.py`、`p8b_locomo.py`、`d4_len.py`）属于已停止推进的 ACRA 架构分支，**未随本仓库发布**；它们对应的实验结论也不在本仓库范围内。

## 已声明的方法边界

- D37R 的 cluster bootstrap 聚类单位是 conversation，共 10 个，分位数不稳。`out/e34`（iters=2000，判定用）与 `out/e35`（iters=5000，报告用）的 CI 数值不同，详见 `out/README.md`。
- D42 的敏感性分析标 `exploratory`，不属于确认性结论。
- 7B 上 D37R 的 `Δsource = +6.60pp`，95% CI `[−4.35, +19.13]`，判定 WEAK，**不复现** 1.5B 的结果。这一点在 `results/02` 中正面报告，未回避。
