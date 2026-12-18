# ACRA 预注册：D43 fixed-foil π-sweep v1.0

**日期**：2026-12-14  
**性质**：D37N v1.1 的固定 foil 标签有效性曲线；独立 seal，不覆盖 D37N。  
**数据**：与 D37N v1.1 同一批 item（LongMemEval oracle knowledge-update，gold-turn 唯一命中，n≥40）。  
**代码**：`acra_repro/p38_d37n_v11.py --mode pi`  
**结果**：`acra_repro/out/e39_pi_sweep_1.5b.json`  
**模型**：Qwen2.5-1.5B-Instruct，fp16，贪心，`max_new_tokens=32`，bs=8。

---

## 0. 问题

D37N v1.1 只给两个端点：π=1（gold 标 document）与 π=0（foil 标 document）。本实验在**同一对 turn、同一候选池、同一 foil** 上，把 `document` 按概率 π 分配给 gold，测：

```
Δ(π) = acc_source(π) − acc_M2
```

并把 π 从 0 扫到 1，估计零点 π*。不假设 π*=0.5。

## 1. 固定项

- item 集：D37N v1.1 的 `INCLUDE` 集，n≥40；不重新挑题。
- 每题的 gold turn 与 foil turn 固定；不换内容、不换候选池、不换 prompt。
- `M2`、`B`、`O` 与 π 无关：各跑一次，作为基线/效度。
- `source` 臂：`document` 优先；只是标签分配随 π 变。

## 2. π 水平与分配

π ∈ {0, 0.25, 0.5, 0.75, 1.0}。

对每个 π：

- `n_gold = round(π * n)`；其余 `n−n_gold` 标 foil。
- π=0 与 π=1：各 1 个分配（全 foil / 全 gold）。
- π∈{0.25,0.5,0.75}：10 个随机分配（seed = 4300 + int(π*100) + j，j=0..9），每个分配精确实现 `n_gold`。
- 每个分配跑一次 `source` 臂；不跑其他臂。

这样每个中间 π 有 10 个 assignment，端点各 1 个；报告 assignment 均值和按 item 的 cluster bootstrap。

## 3. 判分与操纵检查

- 判分同 D37N v1.1 的鲁棒 scorer。
- **操纵检查**：每个 π/assignment 的 `p1_labeled`（source 选中被标 `document` 的 turn 的比例）必须 ≥0.95；否则 `INADMISSIBLE_MANIPULATION`。
- `p1_gold`（source 选中 gold 的比例）应随 π 上升；这是曲线的机制读数。
- 任务效度同 D37N v1.1：`B≤0.35`、`O≥0.90`、`M2≤0.85`；任一失败 → `INADMISSIBLE_TASK`，曲线只作探索性描述，不作主结论。

## 4. 主终点

对每个 π，`acc_source(π)` = 所有 assignment 的 item 级准确率均值；`Δ(π)=acc_source(π)−acc_M2`。

拟合：

```
Δ(π) = a + b·π
π* = −a / b
```

- 主检验：`b > 0` 且 95% CI 下界 >0（按 item cluster bootstrap 10,000 次，seed 17；每次重抽 item 后重算所有 π 的 assignment 均值并重拟合）。
- 次检验：`π* > 0.5`（不对称先验的预测）；报告 π* 的 95% CI，不把 0.5 当零点假设。
- 描述：`Δ(0)`、`Δ(0.5)`、`Δ(1)`、`p1_gold(π)`、`p1_labeled(π)`。

判定（执行前固定）：

| 条件 | 判定 |
|---|---|
| `b>0` 且 CI 下界 >0，π*∈(0,1) | `MONOTONE_PRIOR` |
| `b>0` 但 CI 跨零 | `WEAK_MONOTONE` |
| `b≤0` | `NOT_MONOTONE` |
| 操纵/效度失败 | `INADMISSIBLE_*` |

## 5. 运行顺序

1. `python p38_d37n_v11.py --mode pi --smoke`：6 条 × 2 个 π，检查分配与落盘；
2. `python seal_d43.py`；
3. `python p38_d37n_v11.py --mode pi`；
4. 落盘 `out/e39_pi_sweep_1.5b.json`。

## 6. 停止条件

- D37N v1.1 `INADMISSIBLE_TASK` → 本实验只作探索性，不写“曲线成立”；
- 任一 π 的 `p1_labeled <0.95` → `INADMISSIBLE_MANIPULATION`；
- 不因结果好看改 π 水平、assignment 数、seed、判分或拟合式。

## 7. 一句话

**固定 foil，只动 `document` 的准确率；如果 b>0 且 π*≈0.68，那么 ACRA 的 π=1 是构造端点，窄论文的 π=0/1 是同一先验的两端，零点才是“标签要多准才打得过 BM25”。**
