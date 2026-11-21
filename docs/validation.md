# 验证记录

[中文](validation.md) · [English](validation.en.md)

章节顺序与支持表一致。每节列出设备状态、验证范围、运行证据和阻塞原因。

[功能与芯片支持](support.md) · [验收与复现方法](testing.md)

<a id="unit-tests"></a>

## 上游单测

已记录 host：10 项通过、0 项跳过（`python tools/run_host_tests.py`）。仅 pin、任务/范围模型、上游快照与打包契约，不是设备验收。

| 设备 | 结果 |
| --- | --- |
| CPU | 未验证 |
| NVIDIA / CUDA | 未验证 |
| AMD / ROCm | 未验证 |
| Ascend | 通过 |

**官方套件 / Ascend**

- `smoke`：采集 3、通过 3、失败 0、跳过 0；硬件 Ascend 910B3 (probe)；commit `917da9cd03b4`

<a id="quantize-llama-4"></a>

## LLaMA 量化（quantize_）

上游示例: [`examples/quantize_llama_4.py`](https://github.com/pytorch/ao/blob/917da9cd03b4f7c3653987b7cd73d1beeb1b5807/examples/quantize_llama_4.py)

| 设备 | 结果 | 验证范围与限制 |
| --- | --- | --- |
| CPU | 阻塞 | 官方 lean-import 套件已在 Ascend 上 3/3 通过；量化示例仍需要 Triton/C++ kernel |
| NVIDIA / CUDA | 阻塞 | RTX 4090 实测：在 Jittor/jittor#18190 的兼容改动下 `import torchao` 已能完成（未合并前仍报 torch.sparse.SparseSemiStructuredTensor 等缺失）；官方 quantize_llama_4.py 示例还需要 mslk 与 gated 的 meta-llama/Llama-4-Scout-17B-16E-Instruct 权重，本环境不具备。 |
| AMD / ROCm | 不适用 | ROCm 不在本仓范围内 |
| Ascend | 阻塞 | Ascend 910B3 实测：`import torchao`（0.18.0 源码 pin）在本 shim 下可完成，官方 smoke 套件 3/3 通过；固定上游的 quantize_llama_4.py 在固定 Jittor 环境与原生 PyTorch 环境运行 --help 时均在 import mslk 处报 ModuleNotFoundError。固定 Jittor 运行退出码为 1，尚未进入模型加载。本机无该脚本指定的 meta-llama/Llama-4-Scout-17B-16E-Instruct 权重，匿名配置请求返回 HTTP 403。随后从 MSLK v1.4.0（8345c2f073733dcb6ba83075134a822dc068c0ce）构建仅含 Python 的 wheel。原生 torch_npu 运行脚本 --help 成功，BF16 bmm 在 Ascend 910B3 上通过，对脚本所需的 f8f8bf16_rowwise_batched 算子进行查找时返回 AttributeError。固定 Jittor 使用同一 wheel 时，脚本在导入 mslk.conv 所需的 torch._utils_internal 处失败。 |
