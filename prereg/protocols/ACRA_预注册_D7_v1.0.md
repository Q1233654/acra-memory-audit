# ACRA 预注册 D7 v1.0｜批次 B：天花板（E5–E7）

- 状态：待 seal（seal 后本文件与代码均不得修改）
- 日期：2026-12-13
- 依据：`ACRA_研究实施计划_v3.0.md` 批次 B；G1 结果：1.5B PASS、7B FAIL（`ACRA_E批次A_结果_v0.1.md`）
- 模型范围：**仅 Qwen2.5-1.5B-Instruct（fp16）**；7B 冻结，不进入本批
- 目的：确定检索上限 `p_max` 与生成上限 `c_max`，决定模块线是否继续、以及批次 C 是否启动

## 1. 执行顺序（严格串行）

```
E5（检索上限，无模型）
  → E6（生成上限，oracle）
  → E7（答案格式）
```

E5 的结论决定 E5b 是否触发；E6/E7 不依赖 E5b。

## 2. E5 检索上限

| 项 | 规格 |
|---|---|
| 数据 | LoCoMo，n=200，种子 1000（与 D5 同批） |
| 检索 | BM25（k1=1.2, b=0.75），与 D5 同一实现 |
| 指标 | `p_any@k`、`p_both@k`，k=1,2,5,10,20；首条金标证据的名次分布 |
| 统计 | cluster bootstrap（按对话） |

**定义**：
- `p_any@k`：至少一条金标 evidence 进入 top-k；
- `p_both@k`：全部金标 evidence 都进入 top-k（多跳题才敏感）。

**判定（执行前固定）**：
- `p@20 ≥ 0.85` → **排序问题**：上重排，不换表示；
- `p@20 < 0.60` → **表示问题**：触发 E5b；
- 0.60 ≤ `p@20 < 0.85` → **混合**：重排 + 表示都要试，但优先重排（成本低）。

**E5b（条件触发，仅当 p@20 < 0.60）**：
- dense：`BAAI/bge-small-en-v1.5`，transformers 均值池化，余弦相似度；模型经 ModelScope 下载；
- hybrid：BM25 与 dense 的 reciprocal rank fusion（k=60）；
- 指标同 E5a；
- 若模型下载或加载失败 → E5b 判 **INADMISSIBLE**，只报 E5a，不阻断 E6/E7。

## 3. E6 生成上限（oracle）

| 项 | 规格 |
|---|---|
| 数据 | 同 200 条 |
| 臂 O1 | memory 只放金标 evidence 轮次（按原文顺序）；evidence 为空时回落到 top-2 |
| 臂 O2 | O1 + 1 条 BM25 最高的非 evidence 轮次（干扰项） |
| 解码 | bs=1（逐条，避免右填充），贪心，16 tokens |
| 主指标 | `c_max = acc(O1)` |
| 次指标 | `acc(O2)`、O1−O2 差 |

**判定**：
- `c_max ≥ 0.50` → **PASS**（生成能用证据，预算投检索）；
- `c_max < 0.40` → **FAIL**（先修抽取/prompt/判分）；
- 0.40–0.50 → **UNDETERMINED**。
- `acc(O1) − acc(O2) ≥ 5.0pp` 且 CI 不跨零 → 干扰项效应成立（为 M4 重排提供理论位置）。

## 4. E7 答案格式

| 项 | 规格 |
|---|---|
| 数据 | 前 50 条（种子 1000 的前 50，与 E1 同） |
| 条件 | default（现用）/ short（≤5 词）/ quote（原文引用） |
| 解码 | bs=1，贪心，16 tokens |
| 指标 | acc（substring）、EM、空输出率 |

**判定**：最佳格式 − default ≥ 5.0pp 且 CI 不跨零 → **格式是瓶颈**；否则格式不是主要因素。

## 5. 统计

- 全部区间：cluster bootstrap（10 簇）；
- 不做事后改阈值；不因中间结果加样或停跑；
- E5 只描述，不做显著性检验（全样本枚举）。

## 6. 判定态

`PASS` / `FAIL` / `UNDETERMINED` / `INADMISSIBLE`。

## 7. 执行与盲法

- 子智能体执行（`fork_turns=none`），串行 E5→E6→E7，只回报原始 JSON；
- 主 Agent 在 `out/e5/e6/e7*.json` 落盘前不读结果；
- 任何代码改动须新 Amendment + 新 seal。

## 8. 产物

`out/e5_retrieval.json`、`out/e6_oracle.json`、`out/e7_format.json`、`ACRA_E批次B_结果_v0.1.md`。
