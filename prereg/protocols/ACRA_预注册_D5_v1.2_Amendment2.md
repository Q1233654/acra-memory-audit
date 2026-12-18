# ACRA 预注册 D5 v1.2｜Amendment 2（执行环境修复：关闭 hub kernels）

- 状态：待 seal
- 日期：2026-12-13
- 基础：D5 v1.1 Amendment 1（seal `d933c31e…`），本文件独立 seal，不覆盖前链。

## 1. 触发原因

7B smoke 在模型加载阶段失败，异常为：

```
ValueError: Kernel repository 'kernels-community/rotary' could not verify publisher trust status.
Set trust_remote_code=True or add the repository ID to the trust_remote_code allowlist...
```

来源是 transformers 5.x 默认 `use_kernels=True`：加载时尝试从 Hub 拉取 `kernels-community/rotary` 加速核，并做发布者信任校验。本机为离线/受限网络，无法完成校验。该失败**不涉及**协议、样本、prompt、检索或量化设置。

## 2. 修复方式（唯一改动）

在 `p9b_m4m5_7b.py` 的 `from_pretrained` 调用中增加 `use_kernels=False`，强制回落到 eager rotary 实现：

```python
model = AutoModelForCausalLM.from_pretrained(
    MODEL, quantization_config=bnb, device_map="cuda:0",
    trust_remote_code=True, use_kernels=False,
)
```

不改：模型、量化（NF4/double quant/bf16）、批大小（4）、样本（n=200，种子 1000）、臂定义、prompt、检索、判分。

## 3. 影响声明

- 关闭的是**推理加速核**，不是任何模型参数或算法逻辑；rotary 位置编码由 eager 实现计算。
- 与“使用 hub kernel”的差异限于浮点实现路径，量级应在 1e-6 以下；本实验的效应量级为 pp，不受影响。
- 该改动属于执行环境修复，不改变任何假设、判定规则或分析口径。

## 4. 重新 seal

本 Amendment 与修改后的 `p9b_m4m5_7b.py` 一并写入新的 `prereg/D5_v1.2_seal.json` 与 `D5_v1.2_ledger.jsonl`。v1.0、v1.1 的 seal 与账本继续有效。

## 5. 判定

判定规则完全沿用 v1.1（含补齐的 UNDETERMINED 格、IC 分解、操纵检查）。本 Amendment 不新增假设。
