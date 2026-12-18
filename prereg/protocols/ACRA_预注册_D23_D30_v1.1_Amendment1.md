# ACRA 预注册 D23–D30 v1.1 Amendment 1

**日期**：2026-12-14
**基线**：`ACRA_预注册_D23_D30_v1.0.md`（协议 sha256 `14798e5e…`）
**触发**：7B 正式批次在 `p29_v50.py` 的 `load_4bit()` 解包处失败，尚未进入任何实验。
**范围**：仅修复 7B loader 的返回值解包；不改 D23–D30 的样本、臂、阈值、seed、判定、prompt、统计。

## 变更

`p9b_m4m5_7b.load_4bit()` 返回 `(tok, model)` 两个值；v1.0 代码按三个值解包，导致：

```
ValueError: not enough values to unpack (expected 3, got 2)
```

v1.1 改为：

```python
from p9b_m4m5_7b import load_4bit, MODEL
tok, model = load_4bit()
path = MODEL
```

`MODEL` 是 `p9b_m4m5_7b.py` 中已封存的 7B 路径常量；不新增模型、不改量化配置。

## 证据归属

- **1.5B**：`v1.0` seal 后启动，进程已加载 v1.0 代码；结果归 `D23_D30_v1.0`。
- **7B**：v1.0 启动即失败，未产生 `e31_v50_7b.json`；修复后按 **Amendment 1** 重跑，结果归 `D23_D30_v1.1_Amendment1`。
- 两批共享同一预注册协议与同一实验定义；Amendment 1 只影响 7B 入口代码。

## 封存

- 协议：本文件 + v1.0 预注册（不改 v1.0）
- 代码：`p29_v50.py` 当前版本（Amendment 1 后的 sha256 记录在 `prereg/D23_D30_v1.1_Amendment1_seal.json`）
- 不修改 v1.0 seal、不改 1.5B 结果。

## 一句话

**只修 7B loader 的解包；实验定义不变，1.5B 仍归 v1.0，7B 归 Amendment 1。**
