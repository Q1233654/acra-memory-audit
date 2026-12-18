# ACRA 预注册：D37R / D42 7B 复现 v1.0

**日期**：2026-12-14  
**性质**：1.5B 窄论文结果的 7B 独立复现；不是原 D37R/D42 协议的 Amendment，不覆盖 1.5B seal。  
**基线**：`ACRA_预注册_D37R_D42_v1.0.md`（1.5B，已 seal）  
**代码**：`acra_repro/p33_narrow_7b.py`  
**结果**：`acra_repro/out/e34_narrow_7b.json`

---

## 0. 目的

在 Qwen2.5-7B-Instruct（4bit nf4）上重跑 D37R 和 D42，检验 1.5B 的两个方向是否复现：

- D37R：自然同会话 donor 下，`M4-source-type − M2` 是否仍 ≥10pp；
- D42：去标签内容选择是否仍能恢复大部分标签增益，且 gap 是否仍跨零。

这是**复现**，不是新设计。数据、donor 规则、prompt、候选池、判定阈值全部沿用 1.5B 协议。

---

## 1. 模型与推理

- 模型：`models/Qwen2.5-7B-Instruct`；
- 量化：bitsandbytes 4bit nf4，double quant，compute dtype bfloat16；
- 设备：RTX 4060 Laptop 8GB，`device_map="cuda:0"`；
- 解码：贪心；`max_new_tokens=8`（选择器 4）；
- batch size：1（避免 OOM）；如果 batch=1 仍 OOM，判 `INADMISSIBLE_RESOURCE`，不改模型/数据/阈值。

---

## 2. D37R

完全沿用 `ACRA_预注册_D37R_D42_v1.0.md` §2：

- LoCoMo10；`P9.load_items()`；seed 9500 sample 300；取前 150 个有 summary doc 的 item；
- donor：同会话较早 turn，BM25 ≥ 2.0，同 speaker +0.5；20–400 字符；非问候；不含 gold；非问句；
- doc 标 `document`；donor 标真实 `user`/`assistant`；
- 臂：`M2`、`M4-source-type`、`M4-speaker`、`O`；
- 判定：n<30、O<0.50、M2 p@1>0.50 → INADMISSIBLE；Δ≥10pp 且 CI 下界>0 → CONFIRMED；Δ≤0 → REFUTED；否则 WEAK。

---

## 3. D42

完全沿用 `ACRA_预注册_D37R_D42_v1.0.md` §3：

- D35 condition A 的 112 个 item；
- BM25 top-8，强制正确 doc；
- 去标签选择 prompt；选择 1–8；解析失败回退 M2；
- 臂：`M2`、`M4-source-type`、`M4-content`、`O`；
- 判定：fallback>20% → INADMISSIBLE_SELECTOR；content≥10pp 且 gap≤5pp → CONTENT_SUFFICIENT；content<5pp 且 source≥10pp → LABEL_DEPENDENT；否则 MIXED。

---

## 4. 统计

- 点估计 + 按 `sample` 的 cluster bootstrap 95% CI（5000 次，seed 17）；
- 不做事后改阈值；
- 不把 7B 结果与 1.5B 混合算一个“平均效应”；两个模型分开报。

---

## 5. 运行

1. `python p33_narrow_7b.py --smoke`：6 条，检查 7B 加载、OOM、解析、落盘；
2. `python seal_narrow_7b.py`；
3. `python p33_narrow_7b.py --n 150`；
4. 输出 `out/e34_narrow_7b.json`。

---

## 6. 停止条件

- 7B 加载/OOM：`INADMISSIBLE_RESOURCE`，不降级到 1.5B 冒充 7B；
- D37R n<30：`INADMISSIBLE_LOW_N`；
- D42 fallback>20%：`INADMISSIBLE_SELECTOR`；
- 不跑第三个模型；
- 不因为结果不好看改 donor/prompt。

---

## 7. 一句话

**7B 只回答“1.5B 的方向是不是模型特例”；它不补自然冲突外部效度，也不把这篇稿子自动变成顶会论文。**
