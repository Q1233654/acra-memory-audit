# ACRA 预注册 D17m v1.1（Amendment 1）：执行拆分

**原协议**：D17m v1.0，sha256 `b704c7c7…`，code `p26_model_matrix.py` `d12233fc…`
**触发**：v1.0 进程在写出 `out/e28_model_matrix.json` 之前终止；无结果文件、无判定。v1.0 seal 保留为历史，不覆盖。
**本 Amendment**：只拆执行，不改单元格、样本、选项、seed、prompt、指标、判定。
**日期**：2026-12-14

---

## 1. 拆分

| 文件 | 内容 | 输出 |
|---|---|---|
| `p26a_7b_cat4.py` | 7B 跑 D17a（开放 c_max）、D17c（4 选 1 c_max）、D17d（B/M2/M4） | `out/e28a_7b_cat4.json` |
| `p26b_15b_d17e.py` | 1.5B 跑 D17e（B/M2/M4/O） | `out/e28b_15b_d17e.json` |

两个脚本分别 seal；执行顺序为先 1.5B（快）、后 7B（慢）。任一步失败，只重跑该步，不必重跑另一模型。

## 2. 不变项

- 样本：D17a/c/d 为 `cat==4` n=103；D17e 为 100 条合成冲突 item。
- 选项：D17c/d 为 `Random(2000+idx)`；D17e 为 `Random(3000+i)`。
- 臂：D17d B/M2/M4；D17e B/M2/M4/O。
- 指标：c_max/acc、p@2、cluster bootstrap 10,000、seed=5。
- 7B：nf4 4bit，bs=1，贪心；1.5B：bs=8，贪心。
- 判定：D17m v1.0 §5，纯描述性，不触发主文档版本。

## 3. 失败处理

- 7B 脚本失败：保留日志，报告 traceback；不降低 n、不改 bs、不改 prompt。
- 1.5B 脚本失败：同上。
- 两个都成功后再写 `ACRA_D17m_模型矩阵_结果_v0.1.md`；单边成功不写总报告。

## 4. 封存

本 Amendment 与两个脚本一起 seal，生成 `prereg/D17m_v1.1_seal.json` 与 `D17m_v1.1_ledger.jsonl`；v1.0 的 seal 与 ledger 保留。

## 5. 一句话

**只拆执行，不改问题。** v1.0 无结果，v1.1 补跑同一矩阵。
