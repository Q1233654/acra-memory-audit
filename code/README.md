# 代码目录

本目录是窄论文（D37N / D37R / D42 / D43 / D44 / D45）及其前置批次的可运行代码。所有脚本只依赖 Python 标准库 + `torch` + `transformers`（7B 复现额外需要 `bitsandbytes`）。

## 运行位置

**必须在仓库根目录运行**，脚本使用相对于当前工作目录的 `out/`、`figures/`：

```bash
cd <repo-root>
python code/analyze_narrow.py
python code/make_fig1.py
```

脚本之间的同目录导入（`import p8_locomo`、`import p29_v50` 等）依赖 `sys.path[0] = code/`，因此不要用 `python -m` 或改变入口路径。

## 模型路径

三个模型目录默认解析到 `<repo-root>/models/<name>`，可用环境变量覆盖：

| 环境变量 | 默认值 | 用途 |
| --- | --- | --- |
| `ACRA_MODEL_1_5B` | `models/Qwen2.5-1.5B-Instruct` | 1.5B 全部实验 |
| `ACRA_MODEL_7B` | `models/Qwen2.5-7B-Instruct` | 7B 复现（nf4 4bit） |
| `ACRA_BGE_DIR` | `models/bge-small-en-v1.5` | D28 检索基线 |
| `ACRA_FIG_DIR` | `figures` | 图 1 输出目录 |

默认路径不存在时，脚本回退到 Hugging Face 模型 ID（`Qwen/Qwen2.5-1.5B-Instruct`、`Qwen/Qwen2.5-7B-Instruct`、`BAAI/bge-small-en-v1.5`），由 `transformers` 自行下载。因此**无需预先准备本地模型目录也能跑通**，只是首次会触发下载。

## 数据

见 `../data/README.md`。数据文件不随仓库分发，需自行下载到 `data/`。

## 入口脚本

### 窄论文主链（1.5B）

| 脚本 | 产出 | 说明 |
| --- | --- | --- |
| `p32_narrow.py` | `out/e34_narrow_1.5b.json` | D37R + D42，LoCoMo 10 段对话，n=112 |
| `p38_d37n_v11.py` | `out/e38_d37n_v11_1.5b.json` | D37N v1.1（n=56）+ D43 π-sweep |
| `p45_nolabel.py` | `out/e45_nolabel.json` | D45 no-label 二选一（n=56） |
| `analyze_narrow.py` | `out/e35_narrow_analysis.json` | D35/D36/D37R/D42 汇总与 cluster bootstrap |
| `analyze_d43_delta.py` | `out/e39_pi_sweep_delta_analysis.json` | D43 π-sweep 线性拟合与 D44 判定 |
| `compute_em_15b.py` | 仅 stdout | D37N v1.1 的 EM 指标 |
| `make_fig1.py` | `figures/fig1_pi_curve.svg` | 图 1（纯标准库，无需 GPU） |

### 7B 复现

| 脚本 | 产出 | 说明 |
| --- | --- | --- |
| `p33_narrow_7b.py` | `out/e34_narrow_7b.json` | D37R + D42，7B nf4 |
| `p40_d37n_v11_7b.py` | `out/e40_d37n_v11_7b.json` | D44（D37N v1.1 + D43，7B） |
| `analyze_narrow_7b.py` | `out/e35_narrow_analysis_7b.json` | 7B 汇总 |

### 前置批次

| 脚本 | 产出 | 说明 |
| --- | --- | --- |
| `p31_v60.py` | `out/e33_v60_1.5b.json` | D35 / D36 / D34 反事实 |
| `p34_d42_sensitivity.py` | `out/e36_d42_sensitivity.json` | D42 敏感性（exploratory） |
| `p36_d37n.py` | `out/e37_d37n_1.5b.json` | D37N v1.0（n=70，后被 v1.1 取代） |
| `p29_v50.py` | 无（被依赖） | D23–D30 v5.0，同时提供 `cluster_ci` 等公共函数 |
| `p30_v51.py` | 无（被依赖） | v5.1 补充 |
| `p8_locomo.py` | 无（被依赖） | LoCoMo 数据加载 |
| `p9_m4m5.py` | 无（被依赖） | D5 M4/M5 主体（1.5B） |
| `p9b_m4m5_7b.py` | 无（被依赖） | D5 7B nf4 复现 |

`acra/` 是支撑包：`prereg.py`（预注册账本、配对 bootstrap、TOST、六态判定）、`llm_mve.py`（模型加载与贪心解码）、`memory.py`（M1–M5）、`metrics.py`、`consolidate.py`、`coupling.py`、`attack.py`、`judge.py`、`solver.py`、`tasks.py`、`llm_task*.py`、`llm_ext.py`、`amend*.py`、`run_dry.py`。

## 复现顺序

```
p8_locomo.py（数据） → p31_v60.py → p32_narrow.py → analyze_narrow.py
                                   ↘ p34_d42_sensitivity.py
                     → p36_d37n.py → p38_d37n_v11.py → analyze_d43_delta.py → make_fig1.py
                                                     ↘ p45_nolabel.py
                     → p33_narrow_7b.py → analyze_narrow_7b.py
                     → p40_d37n_v11_7b.py
```

## 已做的路径改写（重要）

发布前对 5 个脚本的模型路径解析做了改写，使脚本不依赖作者本机目录：

| 文件 | 改动 |
| --- | --- |
| `p29_v50.py` | `BGE` 常量改为环境变量 + 相对默认值，新增 `BGE_ID` 回退 HF ID |
| `p38_d37n_v11.py` | `MODEL` 常量同上，`load_model` 参数改为 `str(MODEL) if MODEL.exists() else None` |
| `p45_nolabel.py` | 同上 |
| `p9b_m4m5_7b.py` | `MODEL` 改为 `Path`，新增 `MODEL_ID` 回退 HF ID |
| `make_fig1.py` | 输出路径改为 `ACRA_FIG_DIR` + 相对默认值，并补 `OUT.parent.mkdir(parents=True, exist_ok=True)` |

**这些改动只涉及"模型从哪里加载"，不改变任何计算逻辑、模型权重、解码参数或数据划分。**

副作用：`prereg/` 中 3 个封存件的 `code_sha256` 因此与当前文件不再一致（`D37N_v1.1_seal.json`、`D43_v1.0_seal.json`、`D45_v1.0_seal.json`）。我们没有回写这些哈希——回写等于伪造封存记录。对照值见 `../prereg/README.md`。

## 验证方式

发布前做了以下验证（未重跑 GPU 实验）：

1. 5 个被改文件全部通过 `ast.parse` 语法检查。
2. 全仓库扫描无本机绝对路径、无邮箱、无 API key。
3. 5 个纯 CPU 分析脚本（`analyze_narrow.py`、`analyze_narrow_7b.py`、`analyze_d43_delta.py`、`compute_em_15b.py`、`make_fig1.py`）在改写后完整重跑，输出与发布产物**逐字节一致**（`e35_narrow_analysis.json`、`e35_narrow_analysis_7b.json`、`e39_pi_sweep_delta_analysis.json` 三个 JSON 归一化后完全相同，`fig1_pi_curve.svg` SHA-256 相同）。

GPU 实验脚本（`p32_narrow.py` 等）只做了语法与路径解析检查，未重跑——重跑 1.5B/7B 全批次需数小时 GPU 时间，且改动不影响输出。
