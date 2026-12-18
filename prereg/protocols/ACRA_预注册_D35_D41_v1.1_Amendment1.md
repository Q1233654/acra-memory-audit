# ACRA 预注册 D35–D41 v1.1 Amendment 1

**日期**：2026-12-14
**基线**：D35–D41 v1.0（协议 `6640ebb8…`）
**触发**：D35/D36 首次运行中，代码里的臂名是 `M4-source`，而封存的 `rank_arm` 分支名是 `M4-source-type`；该臂一直退回 M2，导致 D35 三个条件 Δ=0、D36 wrong_doc_rate≈0。结果无效，不是科学结论。

## 变更

- 把 D35/D36 的臂名 `M4-source` 全部改为 `M4-source-type`，与封存函数的实现一致。
- 不改样本、seed、阈值、判定、prompt、数据。
- D35/D36 首次结果作废；重跑后归 `D35_D41_v1.1_Amendment1`。

## 封存

代码 `p31_v60.py` 当前版本；sha256 记录在 `prereg/D35_D41_v1.1_Amendment1_seal.json`。

## 一句话

**只修臂名拼写错误；实验定义不变，首次 D35/D36 结果作废并重跑。**
