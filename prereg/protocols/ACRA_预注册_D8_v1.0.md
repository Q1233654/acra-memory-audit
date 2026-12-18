# ACRA 预注册 D8 v1.0｜批次 D：效度与协议（E11–E13）

- 状态：待 seal
- 日期：2026-12-13
- 依据：`ACRA_研究实施计划_v3.0.md` 批次 D；G2 失败（`ACRA_E批次B_结果_v0.1.md`）
- 目的：回答“负结果能否外推”与“协议本身是否可复现、能否拦住坏数据”
- 模型：Qwen2.5-1.5B-Instruct（仅 E12 使用）

## 1. 执行顺序（严格串行）

```
E11（跨任务通道对比，无模型）
  → E12（D5 前 20 条复现，用模型）
  → E13（判定器负对照，无模型）
```

## 2. E11 跨任务通道对比

| 项 | 规格 |
|---|---|
| 数据 | 合成任务 E3（72 规则 / 8 选项，n=200）的既有结果 `out/exp_e3.json`；LoCoMo 的 D7 结果 `out/e5_retrieval.json`、`out/e6_oracle.json` |
| 不新跑模型 | 仅做结构对比；合成任务的 `p=1.0` 由构造保证（精确规则必在库中，oracle=1.0 佐证） |
| 指标 | p、c（有证据时准确率）、模块效应（L5−L2）、可达上限 |
| 判定 | 若合成任务 `p≥0.95` 且 `c≥0.60`，而 LoCoMo `p≤0.40` 且 `c_max≤0.30` → **CHANNEL_DIFFERENCE**（通道差异成立） |

**说明**：E11 不是新实验，是把两组已验证数字放在同一张表上，检验“零结果源于通道关闭”这一解释。

## 3. E12 协议复现审计

| 项 | 规格 |
|---|---|
| 对象 | D5 v1.0 的 B 臂（`out/p9_m4m5.json` 前 20 条） |
| 方法 | 同种子重放：`random.Random(1000).sample(items, 200)[:20]`；同 BM25、同 prompt、bs=8、贪心 |
| 产物 | `out/e12_repro.json`；**不覆盖** `out/p9_m4m5.json` |
| 指标 | 逐条 `acc_B`、`p_B` 与原件的一致数（0–20） |
| 判定 | 20/20 一致 → **PASS**；否则 **FAIL**，并列出不一致条目 |

## 4. E13 INADMISSIBLE 负对照

| 项 | 规格 |
|---|---|
| 对象 | 判定器逻辑（D5 v1.0/D6 v1.0 的 INADMISSIBLE 条款） |
| 方法 | 构造 5 个运行记录，跑判定函数 |
| 用例 | ① 正常（p=0.325, parse=1.0, empty=0）→ ADMISSIBLE；② 天花板（p=0.99）→ INADMISSIBLE；③ 地板（p=0.02）→ INADMISSIBLE；④ 解析失败（parse=0.50）→ INADMISSIBLE；⑤ 空输出（empty=0.20）→ INADMISSIBLE |
| 判定 | 5/5 正确 → **PASS**；任一漏判 → **FAIL**，列出漏判项 |

**E13 检验的不是模型，而是判定器本身**；它回答“协议会不会静默放过坏数据”。

## 5. 统计与判定态

- E11 只做描述与阈值比较；
- E12 用逐条一致数，不做显著性检验；
- E13 为确定性逻辑检查；
- 判定态：`PASS` / `FAIL` / `CHANNEL_DIFFERENCE`。

## 6. 执行与盲法

- 子智能体执行（`fork_turns=none`），串行 E11→E12→E13；
- 主 Agent 在三个 JSON 落盘前不读结果；
- 不改封存代码；任何改动出新 Amendment + 新 seal。

## 7. 产物

`out/e11_channel.json`、`out/e12_repro.json`、`out/e13_judge.json`、`ACRA_E批次D_结果_v0.1.md`。
