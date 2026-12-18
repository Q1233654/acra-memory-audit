# ACRA 预注册 D31–D34 v1.2 Amendment 2

**日期**：2026-12-14
**基线**：D31–D34 v1.0；Amendment 1（D34 donor 候选 100）
**触发**：Amendment 1 仍在每题重建全量 donor 池，D34 进程长时间无输出；D31–D33 已落盘。
**范围**：只把 donor 轮次列表做全局缓存；不改候选数、BM25 选择、seed、臂、判定。

## 变更

- v1.1：每题遍历其他 sample 的全部 turns，构建 pool，再抽 100。
- v1.2：首次调用时构建一次全局 `_DONOR_CACHE`（sample, text, speaker），之后每题只过滤 + 抽 100；选择仍是 BM25 最高。

## 证据归属

- D31/D32/D33：`D31_D34_v1.0`。
- D34：`D31_D34_v1.2_Amendment2`。
- 不改 v1.0 / v1.1 seal，不改 D31–D33 结果。

## 一句话

**只缓存 donor 列表；D34 的候选与选择规则不变。**
