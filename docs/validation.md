# 验证记录

[中文](validation.md) · [English](validation.en.md)

与支持表由同一份范围和证据生成，每项任务有固定章节。

[支持范围](support.md) · [测试说明](testing.md)

<a id="unit-tests"></a>

## 单测

已记录 host：10 项通过、0 项跳过（`python tools/run_host_tests.py`）。仅 pin、任务/范围模型、上游快照与打包契约，不是设备验收。

| 设备 | 结果 |
| --- | --- |
| CPU | 未验证 |
| NVIDIA / CUDA | 未验证 |
| AMD / ROCm | 未验证 |
| Ascend | 未验证 |

<a id="quantize-llama-4"></a>

## LLaMA 量化（quantize_）

上游示例: [`examples/quantize_llama_4.py`](https://github.com/pytorch/ao/blob/917da9cd03b4f7c3653987b7cd73d1beeb1b5807/examples/quantize_llama_4.py)

| 设备 | 结果 | 未覆盖范围 |
| --- | --- | --- |
| CPU | 阻塞 | torchao v0.18.0 在导入时依赖 torch.sparse._triton_ops_meta，并把 C++ 扩展限制为 torch>=2.11；固定的 Jittor 2.0.2 compat 报告 torch 2.0.2，导入即失败 |
| NVIDIA / CUDA | 阻塞 | torchao v0.18.0 在导入时依赖 torch.sparse._triton_ops_meta，并把 C++ 扩展限制为 torch>=2.11；固定的 Jittor 2.0.2 compat 报告 torch 2.0.2，导入即失败 |
| AMD / ROCm | 不适用 | ROCm 不在本仓范围内 |
| Ascend | 阻塞 | torchao v0.18.0 在导入时依赖 torch.sparse._triton_ops_meta，并把 C++ 扩展限制为 torch>=2.11；固定的 Jittor 2.0.2 compat 报告 torch 2.0.2，导入即失败 |
