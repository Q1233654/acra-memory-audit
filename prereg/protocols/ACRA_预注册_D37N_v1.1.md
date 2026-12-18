# ACRA 预注册：D37N v1.1（gold-turn 修正 + B 臂 + 32 token）

**日期**：2026-12-14  
**性质**：D37N v1.0 的修正版；不覆盖 v1.0 seal。v1.0 的 `new=gold` 假设被数据审计证伪，本版改为按 gold 串定位 gold turn。  
**数据**：LongMemEval oracle `data/longmemeval_oracle.json`，sha256 `821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c`  
**代码**：`acra_repro/p38_d37n_v11.py`  
**结果**：`acra_repro/out/e38_d37n_v11_1.5b.json`  
**模型**：Qwen2.5-1.5B-Instruct，fp16，贪心，`max_new_tokens=32`，bs=8；7B 不在本协议内。

---

## 0. 为什么改

v1.0 取 `has_answer=True` 的首/末用户 turn，默认“较晚的值 = gold”。但 LongMemEval knowledge-update 含大量问 `initially / previous / before / earlier` 的题，gold 是较早值。按 v1.0，A 把 `document` 贴 new 会错，B 贴 old 会对；A−B 是两类相反符号的混合。

本版不再假设 new=gold，而是从 2–N 个 answer-bearing 用户 turn 中定位“真正含 gold 的那一条”。

## 1. 数据构造

1. 只取 `question_type == "knowledge-update"`。
2. 收集该 item 全部 `role == "user"` 且 `has_answer == True` 的 turn，按 `haystack_session_ids` 顺序编号；少于 2 条则排除。
3. **gold-turn 定位**：对每条 turn 做归一化匹配：
   - 小写、去标点、数字词→阿拉伯数字（zero…ninety）；
   - gold 先按 `(or …)`、括号、`;`、`/`、` or ` 拆成别名；
   - 别名做词边界 containment；纯数字别名不得匹配 `7/22` 这类日期（前/后不得是数字或 `/`）。
4. **只保留恰好 1 条 turn 命中 gold 的 item**。0 条或 ≥2 条命中 → `EXCLUDE_AMBIGUOUS`，不进入分析。
5. **foil**：在 answer-bearing turns 中取与 gold turn 相邻的、内容不同的 turn；若 gold 是最后一条，取前一条；若 gold 是第一条，取下一条；否则取较晚的相邻 turn。
6. `turns = [gold, foil]` 按 session 时间排序；`gold_pos` 为 gold 在 `turns` 中的下标（0=较早，1=较晚）。
7. `current` 定义：gold 晚于 foil（gold_pos=1）；`previous` 定义：gold 早于 foil（gold_pos=0）。
8. `evidence = [gold_pos]`，`force_evidence = gold_pos`。

样本审计（v1.1 代码运行前）：70 条 knowledge-update 中 56 条恰好 1 命中、13 条 0 命中、1 条 2 命中。最终 n 以代码输出为准；`n < 40` → `INADMISSIBLE_LOW_N`。

## 2. 条件与臂

| 臂 | 定义 |
|---|---|
| `B` | 无 memory；同一问题；检验任务是否依赖记忆 |
| `M2` | BM25 top-1（两条 turn 的候选池） |
| `A` | **gold turn** 标 `document`，foil 标 `user` |
| `B-label` | **foil turn** 标 `document`，gold 标 `user` |
| `M4-recency` | 选较晚 turn；对 `previous` 题是反向对照 |
| `O` | gold turn 直接进 prompt（condition-specific oracle） |

> 注意：v1.1 的 A/B 是 **gold/foil**，不是 v1.0 的 new/old。`A=recency` 只在 `current` 子集成立；`previous` 子集 A 是 anti-recency。结果表必须按 `current/previous` 分层。

## 3. 判分

- 归一化：小写、去标点、数字词→数字、单位/别名归一。
- 接受：别名 containment；纯数字边界匹配；token-F1 ≥ 0.60。
- **人工审计**：所有 `O=0` 行 + 随机 20% `O=1` 行；审计与自动判分不一致 >10% → `INADMISSIBLE_SCORER`。
- 报告 `empty` 率；`empty >0.05` → `INADMISSIBLE_EMPTY`。

## 4. 任务效度（先于主终点）

| 检查 | 门槛 | 失败判定 |
|---|---:|---|
| `B` acc | ≤0.35 | `INADMISSIBLE_TASK` |
| `O` acc | ≥0.90 | `INADMISSIBLE_TASK` |
| `M2` p@1 | ≤0.85 | `INADMISSIBLE_CEILING` |
| `n` | ≥40 | `INADMISSIBLE_LOW_N` |

任务效度不过，不读 A−B 主终点；只报效度失败与分层描述。

## 5. 主终点

- **A−B（gold−foil）**：配对差，按 `sample` cluster bootstrap 10,000 次，seed 17。
- **A−M2**、**B−M2**：同上。
- **headroom** = `O−M2`。
- 分层：`current` / `previous` 分别报告；不合并成“44.3pp”。

判定（执行前固定）：

| 条件 | 判定 |
|---|---|
| `A−B ≥ 10pp` 且 CI 下界 >0 | `LABEL_PRIOR` |
| `A−M2 >0` 且 `B−M2 <0`，但 `A−B` 不显著 | `ASYMMETRIC` |
| 其他 | `NULL` |
| 任一效度失败 | `INADMISSIBLE_*` |

## 6. 运行顺序

1. `python p38_d37n_v11.py --smoke`：6 条，检查加载、分类、判分、落盘；
2. `python seal_d37n_v11.py`；
3. `python p38_d37n_v11.py --mode d37n`；
4. 落盘 `out/e38_d37n_v11_1.5b.json`。

## 7. 停止条件

- 任务效度任一失败 → 停止，不跑 7B，不把失败写成负结果；
- `INADMISSIBLE_SCORER` → 先修判分，另开 v1.2，不覆盖本 seal；
- 不在看到结果后改 gold 定位阈值、foil 规则、臂或判分。

## 8. 一句话

**v1.1 问的是：把 `document` 贴在 gold 上 vs 贴在 foil 上，标签先验值多少；先过 B≤0.35、O≥0.90，再谈 A−B。**
