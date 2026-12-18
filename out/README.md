# 原始运行输出

本目录是各实验脚本直接写出的 JSON，未经手工编辑（除下文说明的路径脱敏）。论文与 `results/` 中的所有数字都来自这些文件。

| 文件 | 大小 | 产出脚本 | 协议 | 内容 |
| --- | --- | --- | --- | --- |
| `e33_v60_1.5b.json` | 347 KB | `p31_v60.py` | D35/D36/D34 | 反事实批次，含 D34 逐条记录 |
| `e34_narrow_1.5b.json` | 176 KB | `p32_narrow.py` | D37R_D42_v1.0 | D37R + D42，1.5B，n=112 |
| `e34_narrow_7b.json` | 180 KB | `p33_narrow_7b.py` | D37R_D42_7B_v1.0 | 同上，7B nf4 |
| `e35_narrow_analysis.json` | 1.1 KB | `analyze_narrow.py` | — | 1.5B 汇总：D35_A/B/C、D36、D37R、D42 |
| `e35_narrow_analysis_7b.json` | 0.5 KB | `analyze_narrow_7b.py` | — | 7B 汇总：D37R、D42 |
| `e36_d42_sensitivity.json` | 116 KB | `p34_d42_sensitivity.py` | D42 敏感性 | exploratory，n=112，多变体 |
| `e37_d37n_1.5b.json` | 102 KB | `p36_d37n.py` | D37N_v1.0 | D37N v1.0，n=70（已被 v1.1 取代） |
| `e38_d37n_v11_1.5b.json` | 1.1 MB | `p38_d37n_v11.py` | D37N_v1.1 + D43_v1.0 | D37N v1.1（n=56）+ D43 π-sweep 逐条记录 |
| `e39_pi_sweep_delta_analysis.json` | 1.0 KB | `analyze_d43_delta.py` | D43_pi_sweep_v1.0 | π-sweep 线性拟合，verdict = `MONOTONE_PRIOR` |
| `e40_d37n_v11_7b.json` | 757 KB | `p40_d37n_v11_7b.py` | D44_7B_D37N_D43_v1.0 | 7B 版 D37N v1.1 + D43，n=56 |
| `e45_nolabel.json` | 44 KB | `p45_nolabel.py` | D45_no_label_v1.0 | no-label 二选一，n=56，verdict = `CONTENT_INSUFFICIENT` |

## 两套 bootstrap 的差异（D37R 置信区间）

`e34_narrow_1.5b.json` 里的 `D37R.ci` 与 `e35_narrow_analysis.json` 里的 `D37R.ci` 数值不同，不是错误：

- `e34` 的 CI 由 `p29_v50.cluster_ci(iters=2000, seed=17)` 计算，用于**预注册判定**；
- `e35` 的 CI 由 `analyze_narrow.cluster_boot(iters=5000, seed=17)` 计算，是 `results/02` 引用的值。

同数据、同 seed、同聚类单位（conversation，共 10 个），只差迭代次数。实测四档迭代次数：

| iters | 95% CI |
| --- | --- |
| 2000 | [0.0150, 0.2719] |
| 5000 | [0.0196, 0.2738] |
| 10000 | [0.0196, 0.2736] |
| 20000 | [0.0200, 0.2700] |

聚类单位只有 10 个，分位数本身不稳，因此报告值同时给出迭代次数与 seed。

## 路径脱敏

`e33_v60_1.5b.json`、`e34_narrow_1.5b.json`、`e38_d37n_v11_1.5b.json` 三个文件的 `path` 字段原本是作者本机的模型绝对路径，已替换为 `models/Qwen2.5-1.5B-Instruct`。**除该字段外，文件其余字节未改动**，包括 `model`、`n`、逐条 `rows`、`audit`、`verdict`。
