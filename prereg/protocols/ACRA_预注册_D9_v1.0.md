# ACRA 预注册 D9 v1.0｜E14 判定器接入与回溯审判

- 状态：待 seal
- 日期：2026-12-13
- 依据：`ACRA_E批次D_结果_v0.1.md` §3「判定自动需要补最后一段」
- 目的：把六态判定从“主 Agent 手工落”变成“可执行函数”，并用它回溯审判全部已落盘结果，验证它能拦住已知的坏运行

## 1. 约束

`p9_m4m5.py`、`p10_measure.py`、`p11_retrieval.py`、`p12_protocol.py` 均已封存，**不得修改**。因此本实验不 retrofit 旧脚本，而是：

1. 新建独立模块 `acra/judge.py`，实现全部判定规则；
2. 新建 `p13_judge.py`，对既有 `out/*.json` 做后处理审判，并跑负对照；
3. 此后任何新实验必须在写 JSON 前调用 `judge_run()` / `judge_hypothesis()`，由协议强制。

## 2. 判定规则（冻结）

### 2.1 运行可受理性 `judge_run`

输入字段：`p`、`parse_rate`、`empty_rate`、`batch_artifact`（可选布尔）。

判 **INADMISSIBLE** 的任一条件：
- `p ≥ 0.95` 或 `p ≤ 0.05`（指标地板/天花板）；
- `parse_rate < 0.80`；
- `empty_rate > 0.05`；
- `batch_artifact = True`（批量生成伪影，由 E1 类对照认定）。

否则 **ADMISSIBLE**。

### 2.2 假设判定 `judge_hypothesis`

输入：`effect`、`ci=(lo,hi)`、`direction`（`>` 或 `<`）、`partial=0.02`。

| 条件 | 判定 |
|---|---|
| 方向相反（`>` 时 effect<0；`<` 时 effect>0） | REFUTED |
| CI 不跨零且方向一致 | CONFIRMED |
| CI 跨零，`\|effect\| ≥ partial` | PARTIAL |
| CI 跨零，`\|effect\| < partial` | UNDETERMINED |
| 所属运行 INADMISSIBLE | **INADMISSIBLE 覆盖以上全部** |

这是对 D5 v1.1「PARTIAL 只写正向」缺口的对称修复。

## 3. 回溯审判清单（执行前固定）

| 对象 | 输入 | 期望 |
|---|---|---|
| D5 1.5B | p=0.325, parse=1.0, empty=0 | ADMISSIBLE |
| D5b 7B | p=0.325, parse=1.0, empty=0, `batch_artifact=True` | **INADMISSIBLE** |
| D6 E1 1.5B | Δ=−2pp | ADMISSIBLE |
| D6 E1 7B | Δ=+8pp | INADMISSIBLE（batch_artifact） |
| D7 E6 | c_max=0.26, p=0.325 | ADMISSIBLE |
| 合成 5 例 | 同 E13 | 5/5 正确 |

假设判定：

| 假设 | effect | CI | 方向 | 期望 |
|---|---|---|---|---|
| D5-H1（M5） | −0.015 | [−0.055, 0.025] | `>` | REFUTED |
| D5-H2（M4） | +0.015 | [−0.025, 0.055] | `>` | UNDETERMINED |
| D5-H3（IC） | +0.020 | [−0.020, 0.060] | `>` | PARTIAL |
| D5b-H2（M4） | −0.020 | [−0.055, 0.015] | `>` | INADMISSIBLE（运行被否） |

## 4. 验收

- 合成 5 例 5/5；
- D5b 7B 被判 INADMISSIBLE，理由含 `batch generation artifact`；
- D5 1.5B 判 ADMISSIBLE；
- 四条假设判定与上表逐条一致；
- 全部一致 → **PASS**；任一不一致 → **FAIL** 并列出。

## 5. 产物

- `acra/judge.py`（判定函数）
- `p13_judge.py`（回溯审判 + 负对照）
- `out/e14_judge.json`
- `ACRA_E14_判定器_结果_v0.1.md`

## 6. 局限（执行前声明）

- 这是**后处理路径**，不是运行内联判定；旧脚本不会自动调用。
- `batch_artifact` 需由 E1 类对照人工/脚本写入，判定器本身不检测伪影。
- 本实验不改变任何既有判定；只验证规则可执行、可复现。
