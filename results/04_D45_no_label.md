# ACRA D45 no-label 内容选择 —— 结果报告 v0.1

**日期**：2026-12-14
**执行**：另一个 AI 执行会话（未参与协议/代码编写）；不是独立人工复核
**协议**：`prereg/protocols/ACRA_预注册_D45_no_label_v1.0.md`（sealed，未改动）
**代码**：`code/p45_nolabel.py`（模型路径解析已改写，见 `docs/02_运行记录与复现边界.md`；计算逻辑未动）
**结果 JSON**：`out/e45_nolabel.json`
**控制台日志**：`out/e45_console.log`（未发布）
**对照来源**：`out/e38_d37n_v11_1.5b.json`（只读，未重跑）

**说明**：本报告引用的协议、代码与 JSON 均已随本仓库发布，分别在 `prereg/protocols/`、`code/`、`out/`；控制台日志未发布。

---

## 1. 运行元数据

| 项 | 值 |
|---|---|
| smoke 命令 | `python code/p45_nolabel.py --smoke`（工作目录 仓库根） |
| smoke 退出码 | 0 |
| smoke 耗时 | 15.1 s |
| smoke 产物 | `out/e45_nolabel_smoke.json`（n_items=6，n_rows=12，两顺序各 6，invalid=0，empty=0） |
| full 命令 | `python code/p45_nolabel.py`（工作目录 仓库根） |
| full 退出码 | 0 |
| full 开始 | 2026-12-14T22:20:23+08:00 |
| full 结束 | 2026-12-14T22:20:46+08:00 |
| full 耗时 | 22.3 s |
| full 执行的训练/推理配置 | Qwen2.5-1.5B-Instruct，fp16，bs=8，贪心解码；选择 `max_new_tokens=8`，回答 `max_new_tokens=32` |
| n | 56 items / 112 rows（两顺序各 56） |
| 运行环境 | 单卡 8GB（RTX 4060 Laptop），Windows，Python 3.12.10，torch 2.6.0+cu124 |

分段耗时（stdout）：select gold-first 2.2 s，answer gold-first 3.5 s，select foil-first 1.8 s，answer foil-first 3.4 s；其余为模型加载（约 10 s）。

full 只运行一次，未因任何结果重跑。

---

## 2. 哈希核对

**跑前**（与 seal 逐字比对，全部一致）：

| 对象 | 计算值 | seal 值 | 一致 |
|---|---|---|---|
| protocol | `b82c5aeb80202d86182aae6724da167a903cdcba5b5a3c0d6c51a4c3a9e2a19e` | 同左 | ✅ |
| code | `307c68fdea04cb4426112171e6946f8ad5527f1fba5bac9d13c5c478673e31f1` | 同左 | ✅ |
| data | `821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c` | 同左 | ✅ |

**跑后**（full 结束后重新计算）：

| 对象 | 计算值 | 与跑前 |
|---|---|---|
| protocol | `b82c5aeb80202d86182aae6724da167a903cdcba5b5a3c0d6c51a4c3a9e2a19e` | 未变 |
| code | `307c68fdea04cb4426112171e6946f8ad5527f1fba5bac9d13c5c478673e31f1` | 未变 |
| data | `821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c` | 未变 |

结论：`HASH_OK`，无 `HASH_MISMATCH`，无 `POST_HASH_MISMATCH`。seal 文件本身未被写入。

> **注（发布时补记）**：上表的 code 哈希是**封存与运行当时**对原始脚本的计算值。为公开发布所做的模型路径改写（见 `docs/02_运行记录与复现边界.md`）使 `code/p45_nolabel.py` 当前哈希变为 `2fa9f6fb…`，与封存值 `307c68fd…` 不同；协议与数据哈希未受影响。封存值未回写。

---

## 3. 结果表（来自 `out/e45_nolabel.json`）

| 臂 | n | sel_acc | ans_acc | EM | empty | invalid | ans_acc \| sel_gold | ans_acc \| sel_foil |
|---|---|---|---|---|---|---|---|---|
| `NL-gold-first` | 56 | 0.6607 | 0.6250 | 0.2321 | 0.0000 | 0.0000 | 0.9459 | 0.0000 |
| `NL-foil-first` | 56 | 0.4821 | 0.4643 | 0.1607 | 0.0000 | 0.0000 | 0.9259 | 0.0345 |
| `pooled` | 112 | 0.5714 | 0.5446 | 0.1964 | 0.0000 | 0.0000 | 0.9375 | 0.0208 |

- 选择输出全部可解析（invalid=0.0000），回答无空串（empty=0.0000）；无 `INADMISSIBLE_FORMAT` / `INADMISSIBLE_EMPTY` / `INADMISSIBLE_LOW_N` 触发条件。
- 选择分布：gold-first 中答 "1" 37/56、答 "2" 19/56；foil-first 中答 "1" 29/56、答 "2" 27/56。
- 选择一致性（按 sample）：两顺序都选中 gold 22 条，只有一个顺序选中 20 条，两顺序都未选中 14 条。对应平均答案正确率 0.9545 / 0.4750 / 0.0000。
- 15 条 sample 在两个顺序下都回答 "1"——单一位置偏好是主要错误来源之一。

---

## 4. 与 G / F / M2 / O 的对照

对照臂读数（`out/e38_d37n_v11_1.5b.json`，D37N v1.1，n=56，未重跑）：

| 臂 | 定义 | acc |
|---|---|---|
| G | gold turn 标 `document` | 0.9286 |
| F | foil turn 标 `document` | 0.0179 |
| M2 | BM25 top-1 | 0.5893（p@1 = 0.6071） |
| O | gold turn 直接进 prompt | 0.9286 |

配对差（NL 按 sample 在两顺序上平均；cluster bootstrap 10,000 次，seed 17）：

| 对比 | Δ | 95% CI | 含 0 |
|---|---|---|---|
| `NL − M2` | −0.0446 | [−0.1964, 0.1161] | 是 |
| `NL − G` | −0.3839 | [−0.4911, −0.2857] | 否 |
| `NL − F` | +0.5268 | [0.4196, 0.6339] | 否 |

读法：无标签内容选择与 BM25 在统计上不可区分（CI 跨零）；比标签指 gold 低 38.4pp（CI 全负）；比标签指 foil 高 52.7pp（CI 全正）。即 NL 落在 M2 与 G 之间，靠近 M2 一侧。

---

## 5. 判定

**`verdict` 原文**：`CONTENT_INSUFFICIENT`

协议（§4）条件核对：
- `ans_acc = 0.5446 ≤ 0.65` → 成立；
- `sel_acc = 0.5714 ≤ 0.60` → 成立。

两条充分条件同时满足，且不满足 `CONTENT_SUFFICIENT`（要求 ans_acc ≥ 0.80 且 sel_acc ≥ 0.80）。

**按协议解释**：内容选择失败。没有 `document` 标签时，1.5B 模型无法稳定靠内容本身在两段 turn 中挑出 gold；标签确实在替模型做排他性选择。按协议 §0 的措辞，这一臂与“标签在承担排他性选择”一致；但这是行为层面的解释，不等于证明“标签 = 排他性指向”，也不等于“标签只是内容可靠性先验”。

**位置偏差**：`position_bias = 0.1786`（gold-first 0.6607 − foil-first 0.4821），`position_bias_flag = True`（|差| > 0.15）。按协议 §5，只报 `POSITION_BIAS`，**不改主判定**。注意该偏差方向本身与"内容判断"不一致：同一对 turn 仅交换顺序，选中 gold 的比例就掉 17.9pp。

---

## 6. Caveats

1. **两顺序不是独立样本**。gold-first 与 foil-first 是同一批 56 条、同一对 turn、同一模型，只交换呈现顺序。pooled 的 n=112 是把 56 条重复计数两次，pooled 的 CI 宽度因此偏乐观；配对差已按 sample 聚类，但 pooled 单臂读数不应当作 112 个独立观测。
2. **选择 prompt 无来源标签**。两段只以 `Passage 1/2` 出现，不含 `user`/`document`/时间戳。这是本实验的设计变量，也意味着模型没有任何可利用的元数据线索。
3. **回答 prompt 也只显示 `user:`**（`p29_v50.prompt`），不显示 `source` 字段。因此 NL 与 G/F 的差异只来自"选中了哪段"，不来自回答阶段的标签泄漏。
4. **n=56**，单条 sample 权重 1/56 ≈ 1.8pp；所有百分点差异应按此粒度读。13 条 zero_hit、8 条 no_answer_turns 等已在数据构建阶段排除（`audit` 原文在 JSON 内），本实验未重新挑题。
5. **这是 1.5B**。fp16、贪心、bs=8、单次解码，无种子重复。选择阶段的 8-token 上限与"第一个独立 1/2"解析规则是冻结的，未做格式重试；本批恰好 invalid=0，但该解析器对"1."、"Passage 1"等变体是宽松的，对"回答解释后再给数字"则可能截断。
6. **位置偏差与内容判断混在一起**。15 条 sample 两顺序都答 "1"，这既压低 foil-first 的 sel_acc，也说明"选对"里有一部分是位置巧合。本实验无法把两者完全分开；协议也只要求报告偏差，不要求校正。
7. **`ans_acc | sel_foil` 几乎为 0**（pooled 0.0208，即 1/48）。这符合设计：选中 foil 后 prompt 里只有过时/错误事实，模型基本答成 foil 的旧值。它不是"模型不会答"，而是"选择错误即导致答案错误"。

---

## 7. 一句话结论

**不足以替代。** 无标签内容选择 pooled sel_acc = 0.5714、ans_acc = 0.5446，与 BM25 不可区分（Δ = −0.0446，CI 跨零），比标签指 gold 低 38.4pp，判定 `CONTENT_INSUFFICIENT`；在 1.5B 上，`document` 标签不是可有可无的装饰，而是在承担排他性选择，且伴随 0.1786 的位置偏差。
