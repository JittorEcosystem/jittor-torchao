# 验证记录

[中文](validation.md) · [English](validation.en.md)

与支持表由同一份范围和证据生成，每项任务有固定章节。

[支持范围](support.md) · [测试说明](testing.md)

<a id="unit-tests"></a>

## 单测

已记录 host：8 项通过、0 项跳过（`python tools/run_host_tests.py`）。仅 pin、任务/范围模型、示例解析与打包契约，不是设备验收。

| 设备 | 结果 |
| --- | --- |
| CPU | 已验证 |
| NVIDIA / CUDA | 未验证 |
| AMD / ROCm | 未验证 |
| Ascend | 未验证 |

<a id="quantization"></a>

## 量化算子与推理

示例: [`examples/quantization.py`](../examples/quantization.py)

| 设备 | 结果 | 未覆盖范围 |
| --- | --- | --- |
| CPU | 未验证 | 全部配置未验证 |
| NVIDIA / CUDA | 未验证 | 全部配置未验证 |
| AMD / ROCm | 不适用 | ROCm 不在本仓范围内 |
| Ascend | 未验证 | 全部配置未验证 |
