# 数据

数据文件不随仓库分发（体积与许可原因），需自行下载到本目录，文件名必须与下表一致。

| 文件 | 大小 | SHA-256 | 来源 |
| --- | --- | --- | --- |
| `locomo10.json` | 2,805,274 B | `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4` | LoCoMo，`github.com/snap-research/locomo` 的 `data/locomo10.json` |
| `longmemeval_oracle.json` | 15,388,478 B | `821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c` | LongMemEval，`github.com/xiaowu0162/LongMemEval` 的 oracle 切分 |

核对 SHA-256 可确认拿到的是同一版本。本仓库所有实验使用的是上表这两个文件。

## 各批次用到的数据

- **D37R / D42**（`p32_narrow.py`、`p33_narrow_7b.py`）：`locomo10.json`，10 段对话，n=112。
- **D37N v1.0 / v1.1 / D43 / D44 / D45**（`p36_d37n.py`、`p38_d37n_v11.py`、`p40_d37n_v11_7b.py`、`p45_nolabel.py`）：`longmemeval_oracle.json` 的 knowledge-update 子集，n=56（v1.0 为 n=70）。
- **D35 / D36 / D34**（`p31_v60.py`）：`locomo10.json`。

## 备注

`p29_v50.py` 的 D25 在本机没有 LongMemEval 的完整版本，按预注册的 fallback 条款改用 LoCoMo category 2 时间更新集；D28 本机没有 cross-encoder，只跑 BM25 与 BM25+bge-small hybrid，reranker 一路标 `INADMISSIBLE`。这两条限制写在 `prereg/protocols/ACRA_预注册_D23_D30_v1.0.md` 与 `docs/02_运行记录与复现边界.md` 中。
