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
| Ascend | 已验证 |

**官方套件 / Ascend**

- `smoke`：采集 2、通过 2、失败 0、跳过 0；硬件 Ascend 910B3 (probe)；commit `917da9cd03b4`
  不适用：upstream.snapshot.test.test_lean_import.TestLeanImportNoDeviceQuery::test_torchao_import_does_not_query_cuda — 该断言要求导入期间不查询 GPU；Jittor 必须在 import 时初始化设备，场景不适用

<a id="quantize-llama-4"></a>

## LLaMA 量化（quantize_）

上游示例: [`examples/quantize_llama_4.py`](https://github.com/pytorch/ao/blob/917da9cd03b4f7c3653987b7cd73d1beeb1b5807/examples/quantize_llama_4.py)

| 设备 | 结果 | 未覆盖范围 |
| --- | --- | --- |
| CPU | 阻塞 | torchao 已可导入；官方 lean-import 套件 2/3，失败项断言“导入不得查询 GPU”，而 Jittor 在 import 时初始化设备，属于平台语义差异；量化示例仍需要 Triton/C++ kernel |
| NVIDIA / CUDA | 阻塞 | torchao 已可导入；官方 lean-import 套件 2/3，失败项断言“导入不得查询 GPU”，而 Jittor 在 import 时初始化设备，属于平台语义差异；量化示例仍需要 Triton/C++ kernel |
| AMD / ROCm | 不适用 | ROCm 不在本仓范围内 |
| Ascend | 阻塞 | torchao 已可导入；官方 lean-import 套件 2/3，失败项断言“导入不得查询 GPU”，而 Jittor 在 import 时初始化设备，属于平台语义差异；量化示例仍需要 Triton/C++ kernel |
