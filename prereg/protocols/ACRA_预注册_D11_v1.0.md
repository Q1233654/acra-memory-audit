# ACRA 预注册 D11 v1.0｜两端闭环判定（E16–E19）

- 状态：待 seal
- 日期：2026-12-13
- 依据：D10 结果（M4 排序 +0.145 MRR，但对照 −0.075）；D5/D7 的通道结论
- 目的：回答两个问题——(1) M4 的排序收益能否传到端到端答案；(2) M5 的失败是能力问题还是前提问题；(3) 两端同时接入是否有交互

## 1. 执行顺序（严格串行，门禁不过即停）

```
E16 中性对照修复
  → G16：|ΔMRR| < 0.02
E17 M4 端到端
  → G17：Δacc ≥ +5pp 且 CI 不跨零
E18 M5 归因
  → G18：oracle 改写 p ≥ 0.55
E19 双端 2×2（仅当 G17 与 G18 均通过）
```

## 2. 数据与资格

- LoCoMo n=200（种子 1000，与 D5/D10 同批）。
- 主分析资格：evidence 非空、问题点名说话人 X、金标 evidence 的说话人 = X。
- E16 额外资格：金标与锚词有交集（保证中性对照中五条候选都被加分）。
- 资格不足 40 → 该实验 INADMISSIBLE，后续门禁按“不通过”处理。

## 3. E16 中性对照（排序层）

- 池：1 金标 + 4 干扰，**全部来自 X，且全部与锚词有交集**。
- 5 次独立抽样；固定种子（sample×100000 + idx×10 + draw）。
- 臂：M4 off / on；指标 ΔMRR、top-1。
- 判定：`|ΔMRR| < 0.02` 且 CI 落在 ±0.03 内 → **PASS**；否则 **FAIL**（M4 存在未解释偏置，停止后续）。

## 4. E17 M4 端到端（生成层）

- 池：1 金标 + 4 条非 X 干扰（与 D10 条件 A 同构）。
- 臂：M4 off / on；各取 top-1，单条 memory prompt，1.5B 生成，`max_new_tokens=16`。
- 指标：acc（substring）、EM、空输出率；配对 cluster bootstrap。
- 判定：`Δacc ≥ +5.0pp` 且 CI 下界 > 0 → **PASS**；`Δacc < +2.0pp` → **FAIL**（排序收益传不到答案）；中间 → **UNDETERMINED**，不进 E19。

## 5. E18 M5 归因（检索层）

- 三种 query，同一批 200 条，只测 `p@2`：
  1. 原问题；
  2. 模型改写：1.5B 生成 3 条候选 + margin 选择（与 D5 同操作化）；
  3. oracle 改写：从金标 evidence 抽内容词拼成查询（离线构造）。
- 判定：
  - oracle `p ≥ 0.55` 且模型 `p ≤ 0.35` → **CAPABILITY**（改写有上限，是模型能力问题）；
  - oracle `p ≤ 0.35` → **PREMISE_FALSE**（改写不能提升该任务检索，M5 关闭）；
  - 其他 → **MIXED**。
- G18 通过条件：CAPABILITY 或 MIXED 且 oracle ≥0.55；PREMISE_FALSE 则停止，不跑 E19。

## 6. E19 双端 2×2（仅当 G17、G18 通过）

- 因子：M4 on/off × query（原问题 / oracle 改写）。
- 流程：query 检索 top-5 → M4 重排 → top-1 → 单条 memory prompt → 1.5B 生成 → acc。
- 4 臂 × 185 条。
- 主指标：acc；交互项 `IC=(acc45−acc5)−(acc4−accB)`，cluster bootstrap。
- 判定：IC > 0 且 CI 不跨零 → **SYNERGY**；IC < 0 且 CI 不跨零 → **ANTAGONISM**；否则 **NO_INTERACTION**。
- **声明**：oracle 改写是“M5 上限臂”，含金标信息，只用于测交互上限，不代表可部署的 M5。

## 7. 统计与判定态

- 全部区间：cluster bootstrap（按对话，10 簇），10,000 次。
- 判定态：`PASS` / `FAIL` / `UNDETERMINED` / `INADMISSIBLE` / `SYNERGY` / `ANTAGONISM` / `NO_INTERACTION`。
- 不做事后改阈值；不因中间结果加样或停跑。

## 8. 执行与盲法

- 子智能体执行（`fork_turns=none`），一条命令串行四步，脚本内部按门禁提前返回。
- 主 Agent 在 `out/e16_e19.json` 落盘前不读结果。
- 协议与代码 seal 后不得修改。

## 9. 限制（执行前声明）

1. E16/E17 的池是构造的（离线用金标建池），结论只覆盖“竞争结构存在的闭环”。
2. E19 的 oracle 改写含金标信息，只测交互上限，不是部署方案。
3. 单模型（1.5B）、单基准（LoCoMo）、单种子。
4. 生成使用 bs=8；D6 已验证 1.5B 的批量伪影为 −2pp（PASS），7B 不参与。
