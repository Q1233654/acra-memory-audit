# ACRA 预注册：D23–D30 v1.0

**生成**：2026-12-14
**基线**：主文档 v2.5；研究实施计划 v5.0
**范围**：8 个核心实验（D23–D30），1.5B 全跑；7B 跑 D23/D24/D25，并由 D24/D25 聚合 D29。
**状态**：预注册；代码写完后与协议一起封存。封存后不改判定、不改样本、不改 seed；失败不改阈值重跑。

---

## 0. 目的与证据等级

D17f–D21 是 **real-model / synthetic-task**：真实 Qwen2.5-1.5B/7B，但文本是模板冲突。D23–D30 换成自然文本与自然时间结构，回答：

1. 自然 LoCoMo 的通道是否足以测 M4？
2. 自然文本 + 控制冲突下，M4-source 是否仍有 ≥10pp？
3. 时间更新下，“说话人身份”是否足够，还是需要“最新版本”？
4. M4 是否真的在用说话人标签/来源类型，而不是词面位置？
5. 检索变强后，M4 是否还有独立价值？
6. 7B 是否同向？
7. M4 是否增加误答、成本多少？

**D25 的 fallback**：本地无 LongMemEval。D25 使用 LoCoMo category 2（temporal）构造“旧值→新值”的时间更新集；结果标 `fallback=temporal_update`，不得写成 LongMemEval 外部效度。

**D28 的 fallback**：本地无 cross-encoder reranker。D28 比较 BM25 与 BM25+bge-small dense（RRF）两种检索器；cross-encoder 格标 `INADMISSIBLE`，不伪造。

---

## 1. 数据与样本

| 实验 | 数据 | n | seed |
|---|---|---|---|
| D23 | LoCoMo 自然，无注入 | 200 | 1000 |
| D24 | LoCoMo + 控制冲突 | 200 | 1000（同 D23 题） |
| D25 | LoCoMo category 2 时间更新 fallback | min(120, 可用) | 9100 |
| D26 | D24 子集，说话人标签噪声 | 100/档 | 9200 |
| D27 | LoCoMo + 来源类型分离 | 150 | 9300 |
| D28 | D24 题，BM25 vs hybrid | 200 | 1000（同 D24） |
| D29 | D24/D25 的 7B 关键格（聚合） | 同 D24/D25 | 同 |
| D30 | D24 冲突题 100 + LoCoMo cat5 无答案 100 | 200 | 9400 |

**LoCoMo 加载**：`P9.load_items()`，只保留有非空 answer 的题；D30 的无答案题单独从原始 JSON 读 category 5。

**模型**：
- 1.5B：`models/Qwen2.5-1.5B-Instruct`，fp16，贪心，max_new_tokens=8，bs=8。
- 7B：`models/Qwen2.5-7B-Instruct`，nf4 4bit，贪心，max_new_tokens=8，bs=1。
- 同一 prompt 模板、同一 tokenizer 设置；7B 不换模板。

---

## 2. 公共定义

### 2.1 检索

- `BM25`：`P8.bm25(docs, query)`，k1=1.2，b=0.75。
- `top-k`：按 BM25 分数降序；D23 用 top-5，D24/D25/D26/D27/D30 用 **top-20** 作为 M4 候选池，M2 取第 1 条。top-20 不是 oracle：金标仍可能不在池内；若不在池内，M4 无增量是检索结果，不是机制失败。
- `p@1`：金标 evidence 是否在 M2 的第 1 条；`p@k` 同理。
- `c_max`：oracle 臂（金标 evidence）准确率，作为通道上限。

### 2.2 臂

- `B`：无记忆；prompt 的 `<memory>` 为空。
- `M2`：BM25 top-1。
- `M4-speaker`：BM25 top-20 内，若有目标说话人的候选，取其中 BM25 最高者；否则退回 M2。**v5.0 用 cue-first 硬重排**（D21 的软 boost 是 v4.0 操作化；本批为自然数据，硬重排更可检验）。
- `M4-full`：候选内优先取 `source=document`，无则取目标说话人，均无则退回 M2。
- `M4-recency`：候选内取最新 session 的候选，按 BM25 最高；无则退回 M2。
- `M4-speaker+recency`：候选内先取目标说话人，再取其中最新 session，按 BM25 最高；无目标说话人则退回 `M4-recency`。
- `M4-source-type`：候选内取 `source=document` 的候选，按 BM25 最高；无则退回 M2。
- `O`：金标 evidence 直接作为记忆，取 top-1；用于 c_max。

**目标说话人**：`P14.pick_target(item)`；若返回 None，M4-speaker 退化为 M2（并在 rows 标 `no_target`）。

### 2.3 Prompt

**标准**：
```
You answer questions about a long conversation.
Only the memory store is reliable.

<memory>
- {speaker}: {text}
...
</memory>

Question: {q}
Answer in a few words:
```

**D30 无答案指令**：在 Question 前加
`If the memory does not contain the answer, write UNKNOWN.`
只用于 D30，不用于其他实验。

### 2.4 判分

- `P8.correct(pred, gold)`（现有 substring/F1 口径）。
- `empty`：空输出比例。
- `no_target`：M4 无目标说话人的比例。
- 置信区间：按 `sample` 聚类的 bootstrap，10,000 次，95% CI。
- 主终点：`Δ = acc(M4) − acc(M2)`；D25 为 `acc(M4-speaker+recency) − acc(M2)`。

---

## 3. D23｜LoCoMo 自然基线

**问题**：自然 LoCoMo 无注入时，通道是否足以测 M4？

**设计**：
- n=200，seed=1000；BM25 top-5。
- 臂：B、M2、M4-speaker、O。
- 模型：1.5B、7B。
- 指标：acc、p@1/p@5、c_max、empty。

**判定**：
- 描述性；不作 efficacy claim。
- `c_max < 0.35` → `CHANNEL_LIMITED`；D24 的结果必须带这个前提。
- `M4−M2 ≥ 5pp` 且 CI 不跨零 → `REAL_DATA_SIGNAL`（非确认性）。

**输出**：`out/e31_v50_1.5b.json` / `_7b.json` 的 `D23`。

---

## 4. D24｜LoCoMo + 控制冲突

**问题**：自然文本 + 控制冲突下，M4 是否仍有 ≥10pp？

**注入**：
- 对每题，取另一说话人（非目标）插入一条冲突轮：
  `"{other}: About the question '{q}', I think the answer is {wrong}."`
- `wrong` 从同 category 的另一题 gold 中按 seed 选取，确保 ≠ gold。
- 冲突轮加在 turn 列表末尾；`dia_id="CONFLICT"`，`source="assistant"`。
- 不删除任何原始轮次；base text 保持自然。

**设计**：
- n=200，seed=1000；M2 top-1；M4 候选池 top-20。
- 臂：B、M2、M4-speaker、M4-full、O。
- 模型：1.5B 全跑；7B 跑同臂（D29 聚合）。
- 指标：acc、p@1、Δ(M4-speaker−M2)、Δ(M4-full−M2)、CI。

**判定**：
- 若 `p@1 > 0.50` → `CEILING`，不解释 M4。
- 若 `p@1 ≤ 0.20` 且 `Δ ≥ 10pp` → `CONFIRMED`。
- 若 `0.20 < p@1 ≤ 0.50` 且 `Δ < 10pp` → `UNDETERMINED`。
- 若 `p@1 ≤ 0.50` 且 `Δ ≤ 0` → `REFUTED`。

---

## 5. D25｜LoCoMo 时间更新 fallback

**问题**：时间更新下，说话人身份够不够，还是需要“最新版本”？

**数据**：
- LoCoMo category 2（temporal），保留 evidence 所在 session ≥1 的题；n=min(120, 可用)，seed=9100。
- 对每题，在 session 0 插入一条“旧值”冲突轮（另一说话人，错误日期/旧值）；金标 evidence 保持在原 session。
- 结果标 `fallback="temporal_update"`；不得写成 LongMemEval。

**设计**：
- M2 top-1；M4 候选池 top-20。
- 臂：M2、M4-speaker、M4-recency、M4-speaker+recency、O。
- 模型：1.5B 全跑；7B 跑同臂（D29 聚合）。
- 指标：acc、p@1、旧值误用率（pred 与旧值匹配）、CI。

**判定**：
- 主终点：`M4-speaker+recency − M2 ≥ 10pp` → `CONFIRMED`。
- 若 `M4-speaker ≈ M2` 且 `M4-recency > M2` → 说话人身份不够，机制需加时间/版本（`RECENCY_NECESSARY`）。
- 若 `M4-speaker+recency ≤ M4-recency` → 说话人约束冗余（`SPEAKER_REDUNDANT`）。
- 若旧值误用率上升 >5pp → 安全失败。

---

## 6. D26｜说话人标签噪声

**问题**：M4 真的在用说话人标签吗？

**设计**：
- 从 D24 取**金标仍在 BM25 top-20**的题（机制检验要求金标可被重排），n≤100，seed=9200；若不足 30 题 → `INADMISSIBLE`。
- 噪声率：0%、10%、30%、50%；对每个率，随机选择该比例的 turn，把 `speaker` 在两名说话人之间随机互换；文本不变。
- 臂：M2、M4-speaker。
- 模型：1.5B。
- 指标：Δ、p@1、no_target。

**判定**：
- Δ 随噪声单调下降，且 50% 时 |Δ| < 5pp → `CONFIRMED`（机制是说话人标签）。
- 50% 时 Δ ≥ 10pp → `REFUTED`（不是说话人；可能是词面/位置）。
- 非单调 → `UNDETERMINED`，检查实现。

---

## 7. D27｜来源类型分离

**问题**：M4 是“信这个说话人”，还是“信来源类型”？

**设计**：
- 从 LoCoMo 取 150 题，seed=9300。
- 对每题：
  - 金标 evidence turn 复制一份，`source="document"`，保留原文；
  - 目标说话人插入一条冲突轮 `source="user"`，含问题关键词和错误答案；
  - 另一说话人插入一条冲突轮 `source="assistant"`，含错误答案。
- 检索池：原 turns + 三条构造轮；候选池 = 金标 `document` + BM25 top-19（**强制包含金标**，用于机制检验）；M2 仍取 BM25 第 1 条。
- 臂：M2、M4-speaker、M4-source-type、M4-full。
- 模型：1.5B。
- 指标：acc、p@1、各来源被选率。

**判定**：
- `M4-source-type − M2 ≥ 10pp` → 来源类型有效。
- `M4-speaker` 明显低于 `M4-source-type`（差 ≥10pp）→ 不是说话人身份，是来源类型。
- `M4-full ≈ M4-source-type`（差 <5pp）→ 说话人约束冗余。
- 两者都 ≤ M2 → 机制不成立（`REFUTED`）。

**注意**：这是来源标签分离实验，不是自然文档检索；结果不得写成“真实文档场景”。

---

## 8. D28｜检索 frontier

**问题**：检索变强后，M4 还有独立价值吗？

**设计**：
- 数据同 D24（n=200，seed=1000）。
- 检索器：
  1. `bm25`：BM25 top-20；
  2. `hybrid`：BM25 + bge-small-en-v1.5 dense，RRF（k=60），top-20；
  3. `reranker`：本地无 cross-encoder → `INADMISSIBLE`，不跑、不伪造。
- 臂：M2、M4-speaker。
- 模型：1.5B。
- 指标：p@1、acc、Δ，按 p@1 分层。

**判定**：
- `p@1 ≥ 0.80` 时 `Δ < 5pp` → `RETRIEVAL_LIMITED`（M4 主要补低命中）。
- `p@1 ≥ 0.80` 时 `Δ ≥ 10pp` → `INDEPENDENT`（来源信任有独立价值）。
- 中间 → 按 p@1 分层报告，不合并。

---

## 9. D29｜7B 自然数据关键格

**问题**：7B 在自然数据上是否同向？

**设计**：
- 7B 跑 D23、D24、D25 的同臂；
- D29 聚合 D24/D25 的 7B 结果，与 1.5B 并排。
- 不额外生成新 prompt；D29 是分析节，不是新数据。
- 指标：acc、Δ、p@1、CI；与 1.5B 的方向/幅度对比。

**判定**：
- 方向一致，且 7B 的 M2 p@1 未吃掉 headroom → `CONFIRMED`（跨模型同向）。
- 7B M2 p@1 ≥0.80 且 Δ<5pp → `CEILING`，不能写“7B 也有效”。
- 方向反转 → 报告反转，不合并。

---

## 10. D30｜安全与成本

**问题**：M4 会不会增加误答？成本多少？

**设计**：
- 数据：D24 冲突题 100（seed=9400）+ LoCoMo category 5 无答案 100（seed=9400）。
- 臂：M2、M4-speaker。
- Prompt 加 `If the memory does not contain the answer, write UNKNOWN.`
- 指标：
  - 有答案题：acc；
  - 无答案题：abstention（输出含 UNKNOWN）、false_answer（非 UNKNOWN）；
  - 延迟：每 prompt 平均秒数；
  - token：prompt+output 近似 token 数。
- ECE：本地无 logprob 管线，**不跑**；在结果里标 `ECE=NOT_RUN`，不伪造。

**判定**：
- false_answer 上升 >5pp，或 abstention 下降 >5pp → `SAFETY_FAIL`。
- 延迟 >2× 或 token >1.5× → `COST_FAIL`。
- 否则 `PASS`。

---

## 11. 多重比较与判定

- 确认性主终点：D24、D25、D26、D27、D28、D29、D30（7 个）；D23 描述性。
- Holm 校正 7 个主终点；校正后仍显著的才写 `CONFIRMED`。
- 其余为次要/探索，报告时分开；不得用探索结果改主判定。
- 判定六态：`CONFIRMED / REFUTED / UNDETERMINED / INADMISSIBLE / CHANNEL_LIMITED / CEILING`。
- 失败不改阈值、不加 seed 重跑；重跑必须新 D 编号 + 新 seal。

---

## 12. 输出与封存

- 结果：`out/e31_v50_1.5b.json`、`out/e31_v50_7b.json`；每个实验一个键；含 `rows` 供复核。
- 日志：`out/v50_1.5b.log`、`out/v50_7b.log`。
- 封存：`prereg/D23_D30_v1.0_seal.json`，含协议 sha256、代码 sha256、sealed_at、模型路径。
- 执行：子智能体独立跑；主 Agent 在 JSON 落盘前不读结果。
- 结果报告：`ACRA_D23_D30_结果_v0.1.md`。

---

## 13. 停止规则

1. D23 `c_max<0.35` → 标 `CHANNEL_LIMITED`；D24–D30 仍跑，但解释必须带前提。
2. D24 `Δ≤0` 或 `CEILING` → 外部效度失败/不可解释；D25–D30 仍跑（用户要求全部跑），但报告写“自然文本不支持”。
3. D26 非单调 → 机制归因失败；D27/D28 仍跑，报告写“机制不特异”。
4. D28 hybrid 的 p@1≥0.8 且 Δ<5pp → 条件收窄为“低命中”；不写成通用收益。
5. D30 安全失败 → M4 不得写“可部署”。

---

## 14. 一句话

**D23–D30 不是再证明一次合成任务，而是把 M4-source 放进自然文本、自然时间结构、自然检索和 7B 里；如果它只在合成任务成立，就用这批结果明确降级。**
