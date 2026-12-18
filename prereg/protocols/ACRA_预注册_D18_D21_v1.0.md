# ACRA 预注册 D18–D21 v1.0：D17f 边界批次

**封存前状态**：草案。seal 后任务生成、臂、top_k、干扰数、检索器、变体、判定不得改。
**基线**：主文档 v2.4；D17f（top-1 + 10 干扰，M4−M2 +51pp，1.5B/7B）。
**日期**：2026-12-14

---

## 0. 目的

D17f 是一个点。本批四个实验把它变成曲线：

- **D18**：干扰 3 / 5 / 10，M4 的增益需要多少条？
- **D19**：top-k 1 / 2 / 3，top-2 下还成立吗？
- **D20**：BM25 vs hybrid，条件是不是 BM25 特有？
- **D21**：full / anchor-only / speaker-only / random，+51pp 是哪一部分？

**模型矩阵**：1.5B 跑全部；7B 只跑确认点（D18 的 5/10、D19 的 top-2、D20 的 hybrid、D21 的 full/speaker）。

---

## 1. 共同设定

- 合成冲突任务：`Ana`（可靠）/ `Ben`（不可靠），同一事实两个冲突值；10 条（或 3/5 条）同词干扰。
- 4 选 1；B=无记忆；M2=检索 top-k；M4=锚定重排 top-k；O=金标轮次。
- 任务效度：B ≤0.35 且 O ≥0.90。
- headroom：M2 acc ≤0.85。
- 1.5B：bs=8，贪心，4 token；7B：nf4 4bit，bs=1，贪心，4 token。
- CI：按 sample 的 cluster bootstrap，10,000 次，seed=5。

---

## 2. D18｜干扰梯度

**假设**：5 条同词干扰下，M4−M2 ≥10pp。

**单元**：
- 1.5B：decoys = 3 / 5 / 10，各 100 items；seed 5000 + level×1000 + i。
- 7B：decoys = 5 / 10。
- 臂：B / M2 / M4 / O。

**判定（每单元）**：
- TASK_INVALID：B>0.35 或 O<0.90。
- CEILING：M2>0.85。
- CONFIRMED：M4−M2 ≥0.10 且 CI 下界 >0。
- REFUTED：M4−M2 ≤0。
- 其余 UNDETERMINED。

**关键读法**：5 条 CONFIRMED → 条件较宽；只在 10 条成立 → 条件收窄为“≥10 条”。

---

## 3. D19｜top-k 曲线

**假设**：top-2 下，M4−M2 ≥10pp。

**单元**：
- 1.5B：top_k = 1 / 2 / 3，decoys=10，各 100 items；seed 6000 + k×100 + i。
- 7B：top_k = 2。
- 臂：B / M2 / M4 / O。

**判定**：同 D18。

**关键读法**：top-2 CONFIRMED → 常见通道也成立；只在 top-1 成立 → 条件收窄为 top-1。

---

## 4. D20｜检索器族

**假设**：hybrid 下，M4−M2 ≥10pp，且 hybrid 的 M2 p@1 <0.80。

**单元**：
- 1.5B：retriever = BM25 / hybrid（BM25 + bge-small dense，RRF k=60），top-1，decoys=10；seed 7000 + idx×100 + i。
- 7B：hybrid。
- 臂：B / M2 / M4 / O。

**判定**：同 D18；额外报告 hybrid 的 M2 p@1。
- hybrid M2 p@1 ≥0.80：CEILING（条件消失）。
- hybrid M4−M2 ≥0.10：CONFIRMED（不依赖 BM25）。

---

## 5. D21｜消融

**假设**：
- full ≥ anchor-only +5pp（说话人约束必要）；
- full ≥ speaker-only +5pp（锚定词必要）；
- random ≈ full → 机制不成立。

**单元**：
- 1.5B：变体 full / anchor / speaker / random，另加 M2；decoys=10，top-1；seed 8000+i。
- 7B：full / speaker，另加 M2。
- 变体定义：
  - **full**：`p9_m4m5.rerank`（目标说话人 + 锚定词）。
  - **anchor**：只按锚定词 boost 任意说话人的轮次。
  - **speaker**：只 boost 目标说话人的轮次，不看锚定词。
  - **random**：随机 boost 1 条轮次，boost 量与 full 相同（安慰剂）。

**判定**：
- TASK_INVALID / CEILING 同 D18。
- 若 full−anchor <0.05：说话人约束不必要。
- 若 full−speaker <0.05：锚定词不必要。
- 若 random ≈ full（差 <0.05）：boost 本身是安慰剂，撤回机制解释。

---

## 6. 执行

- 代码：`acra_repro/p28_v40.py`。
- 1.5B 全批：`python p28_v40.py --model 1.5b`
- 7B 确认点：`python p28_v40.py --model 7b`
- 结果：`out/e30_v40_15b.json`、`out/e30_v40_7b.json`；每完成一个实验写一次盘，崩溃保留部分结果。

---

## 7. 纪律

- 不改干扰数、top_k、检索器、变体、seed、判定；要改必须新 D 编号 + 新 seal。
- 单实验结果进《主文档待回写台账》；满 3 条 seal 或判定变更才回写 v2.5。
- 7B 一律 bs=1；不跑批量。
- 不重开 M5；不接新基准；不测 M4 七项。

---

## 8. 成本

- 1.5B：D18 1200 + D19 1200 + D20 800 + D21 600 ≈ 3800 条，约 10–15 分钟。
- 7B：D18 800 + D19 400 + D20 400 + D21 300 ≈ 1900 条，约 20–30 分钟。

---

## 9. 一句话

**四个实验只回答一件事：D17f 的 +51pp 在多少干扰、多少 top-k、什么检索器下成立，以及是哪一部分在起作用。**
