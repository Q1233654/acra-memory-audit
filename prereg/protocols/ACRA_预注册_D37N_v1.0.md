# ACRA 预注册：D37N v1.0

**日期**：2026-12-14  
**目的**：用真正的自然知识更新冲突，检验 source-label 先验是否会压过“后值优先”的自然更新。  
**数据**：LongMemEval oracle（`longmemeval_oracle.json`，sha256 `821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c`）  
**代码**：`acra_repro/p36_d37n.py`  
**结果**：`acra_repro/out/e37_d37n_1.5b.json`

---

## 0. 为什么不是 D37R

D37R 用的是 LoCoMo 同会话 donor，是自然干扰，不是自然冲突。D37N 用 LongMemEval 的 `knowledge-update`：

- 每条 item 有真实旧值与真实新值；
- 两个值都来自真实用户 turn；
- 不是模板注入，也不是随机 donor。

这是本文需要的“真正自然冲突”最小集。

---

## 1. 数据构造

从 `data/longmemeval_oracle.json` 取 `question_type=="knowledge-update"` 的 78 条。

对每条：

1. 收集所有 `has_answer=True` 的 turn；
2. 取最早一条为 `old`，最晚一条为 `new`；
3. 若 `old` 与 `new` 规范化后相同，跳过；
4. 得到 70 条可用 item。

每条 item 的候选池只有两个真实 turn：

- `old`：较早的值；
- `new`：较晚的值，金标答案指向它。

`turns` 的 `sess` 分别为 0 和 1；`evidence=[1]`；`force_evidence=1`。  
`gold` 强制转字符串（LongMemEval 的 `answer` 可能是 int，第一次全量跑因此报 `AttributeError`；这是代码 bug，已修，未产生结果）。

---

## 2. 条件

| 条件 | old 标签 | new 标签 | 含义 |
|---|---|---|---|
| A | `user` | `document` | 正确标签：新值=document |
| B | `document` | `user` | 错贴标签：旧值=document |

内容完全相同，只换标签。

---

## 3. 臂

| 臂 | 策略 |
|---|---|
| `M2` | BM25 top-1 |
| `M4-source-type` | 优先 `source=="document"` |
| `M4-recency` | 优先 `sess` 更大的 turn |
| `O` | 金标 `new` |

---

## 4. 指标与判定

- 准确率：项目 `P8.correct`（exact containment / F1）。
- `Δsource_A = acc_A(M4-source) − acc_A(M2)`。
- `Δsource_B = acc_B(M4-source) − acc_B(M2)`。
- `Δrecency = acc(M4-recency) − acc(M2)`（A/B 标签不影响 recency，合并报）。
- 有效性：
  - n < 50 → `INADMISSIBLE_LOW_N`；
  - `acc(O) < 0.50` → `INADMISSIBLE_CHANNEL`；
  - `p@1(M2) > 0.90` → `INADMISSIBLE_CEILING`。
- 解释：
  - A 正、B 负，且 recency 正 → **标签先验可以压过自然更新**；
  - A 正、B 不负，或 recency 远大于 source → **自然更新主导，标签先验不稳健**；
  - A/B 都近零 → **自然冲突下标签无效**。

不做“事后改阈值”；不把 `INADMISSIBLE_CHANNEL` 写成负结果。

---

## 5. 运行

1. `python p36_d37n.py --smoke`：6 条；
2. `python seal_d37n.py`；
3. `python p36_d37n.py --n 70`；
4. 落盘 `out/e37_d37n_1.5b.json`。

---

## 6. 停止条件

- 7B 不在本协议内；D37N 先做 1.5B。
- 不跑 7B 来救 1.5B 结果。
- O 通道失败就停，不换数据集/换 metric 救。

---

## 7. 一句话

**D37N 问：当真实旧值和新值冲突时，`document` 标签能不能让模型选旧值？如果能，标签先验就不只是模板效应。**
