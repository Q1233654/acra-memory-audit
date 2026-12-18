# ACRA 预注册：D44 7B D37N v1.1 + D43 replication v1.0

**日期**：2026-12-14  
**性质**：D37N v1.1 / D43 的 7B 规模检查；独立 seal，不与 1.5B 混合。  
**数据**：与 D37N v1.1 同一批 item（LongMemEval oracle knowledge-update，gold-turn 唯一命中，n=56）。  
**代码**：`acra_repro/p40_d37n_v11_7b.py`  
**结果**：`acra_repro/out/e40_d37n_v11_7b.json`  
**模型**：Qwen2.5-7B-Instruct，nf4 4bit，double quant，bf16 compute，bs=1，贪心，`max_new_tokens=32`。

---

## 0. 目的

1. 5B 的 D37N v1.1 与 D43 是否在 7B 上同向；
2. 7B 的 A−B 与 π* 是否改变（标签先验是变小、变大，还是曲线变平）；
3. 只作规模检查，不与 1.5B 合并算“平均效应”，不写 scaling law。

## 1. 数据与构造

完全沿用 D37N v1.1：

- `knowledge-update` 78 条；gold-turn 唯一命中 56 条（13 zero-hit、1 multi-hit、8 no-answer-turn 排除）。
- `current` 48 条，`previous` 8 条。
- gold/foil 按 v1.1 规则；`turns` 两 turn，`gold_pos` 固定。
- 7B 不重新挑题、不改 foil、不改 prompt。

## 2. 臂

| 臂 | 定义 |
|---|---|
| `B` | 无 memory |
| `M2` | BM25 top-1 |
| `G` | gold turn 标 `document` |
| `F` | foil turn 标 `document` |
| `M4-recency` | 选较晚 turn |
| `O` | gold turn 进 prompt |

## 3. 判分

- 主判分：与 1.5B 相同的鲁棒 scorer（归一化、别名 containment、数字边界、token-F1 ≥0.60）。
- 次判分：`normalized EM`（归一化后 pred 与 gold 或 gold 别名完全相等）；单独报告，不与主判分混用。
- 人工审计：所有 `O=0` 行 + 随机 20% `O=1` 行；主判分与审计不一致 >10% → `INADMISSIBLE_SCORER`。
- `empty >0.05` → `INADMISSIBLE_EMPTY`。

> 7B 的旧 D37R/D42 数字是 substring/F1；本协议不用旧数字。主判分与 1.5B v1.1 同一套，另报 EM，避免把 substring 当准确率。

## 4. 任务效度（先于主终点）

| 检查 | 门槛 | 失败判定 |
|---|---:|---|
| `B` acc | ≤0.35 | `INADMISSIBLE_TASK` |
| `O` acc | ≥0.90 | `INADMISSIBLE_TASK` |
| `M2` p@1 | ≤0.85 | `INADMISSIBLE_CEILING` |
| `n` | ≥40 | `INADMISSIBLE_LOW_N` |

任务效度不过，不读 A−B/π* 主终点；只报效度失败。

## 5. D37N v1.1 主终点

- `A−B`（G−F）配对差，按 `sample` cluster bootstrap 10,000 次，seed 17。
- `A−M2`、`B−M2`、`headroom=O−M2`。
- 分层：current 48 / previous 8。

判定：

| 条件 | 判定 |
|---|---|
| `A−B ≥10pp` 且 CI 下界 >0 | `LABEL_PRIOR` |
| `A−M2>0` 且 `B−M2<0`，但 A−B 不显著 | `ASYMMETRIC` |
| 其他 | `NULL` |
| 效度失败 | `INADMISSIBLE_*` |

## 6. D43 π-sweep

同一批 56 条、同一固定 foil、同一 prompt：

- π ∈ {0, 0.25, 0.5, 0.75, 1}；`n_gold=round(π·n)`。
- 端点 1 个 assignment；中间每个 π **5 个**随机 assignment（seed 4400+int(π·100)+j）。7B 的 assignment 数比 1.5B 少一半，是 compute-bound 的规模检查；不改变 seed 规则、不改变 π 水平。
- 每个 assignment 只跑 `G` 臂；`B`/`M2`/`O` 各一次。
- 操纵检查：`p1_labeled≥0.95`。
- 主终点：`Δ(π)=acc_source(π)−acc_M2`，拟合 `Δ=a+bπ`，`π*=−a/b`；按 item cluster bootstrap 10,000 次。

判定：

| 条件 | 判定 |
|---|---|
| `b>0` 且 CI 下界 >0、π*∈(0,1) | `MONOTONE_PRIOR` |
| `b>0` 但 CI 跨零 | `WEAK_MONOTONE` |
| `b≤0` | `NOT_MONOTONE` |
| 操纵/效度失败 | `INADMISSIBLE_*` |

## 7. 运行

1. `python p40_d37n_v11_7b.py --smoke`：6 条，检查 7B 加载、OOM、判分、落盘；
2. `python seal_d44.py`；
3. `python p40_d37n_v11_7b.py`；
4. 落盘 `out/e40_d37n_v11_7b.json`。

## 8. 停止条件

- 7B 加载/OOM：`INADMISSIBLE_RESOURCE`，不降级到 1.5B 冒充 7B；
- 任务效度失败：停止，不写规模结论；
- `p1_labeled<0.95`：`INADMISSIBLE_MANIPULATION`；
- 不因结果好看改 π、assignment、seed、判分或拟合；
- 不把 7B 与 1.5B 混合算一个“平均 π*”。

## 9. 一句话

**7B 只回答“1.5B 的 A−B 与 0.63 零点是不是模型特例”；它不补自然冲突外部效度，也不把本文变成 scaling law。**
