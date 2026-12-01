# 验证记录

[中文](validation.md) · [English](validation.en.md)

章节顺序与支持表一致。每节列出设备状态、验证范围、运行证据和阻塞原因。

[功能与芯片支持](support.md) · [验收与复现方法](testing.md)

<a id="unit-tests"></a>

## 上游单测

已记录 host：10 项通过、0 项跳过（`python tools/run_host_tests.py`）。仅 pin、任务/范围模型、上游快照与打包契约，不是设备验收。

| 设备 | 结果 |
| --- | --- |
| CPU | 通过 |
| NVIDIA / CUDA | 通过 |
| AMD / ROCm | 未验证 |
| Ascend | 通过 |

**官方套件 / CPU**

- `smoke`：采集 1、通过 1、失败 0、跳过 0；硬件 AMD EPYC 7543 32-Core Processor (probe)；commit `917da9cd03b4`
  不适用：upstream.snapshot.test.test_lean_import.TestLeanImport::test_torchao_import_does_not_initialize_cuda — 官方测试以 @unittest.skipIf(not torch.cuda.is_available()) 限定仅在 CUDA 设备运行，无 GPU 的 CPU 环境不适用
  不适用：upstream.snapshot.test.test_lean_import.TestLeanImport::test_torchao_import_is_fork_safe — 官方测试以 @unittest.skipIf(not torch.cuda.is_available()) 限定仅在 CUDA 设备运行，无 GPU 的 CPU 环境不适用
- `models`：采集 3、通过 3、失败 0、跳过 0；硬件 AMD EPYC 7543 32-Core Processor (probe)；commit `917da9cd03b4`

**官方套件 / NVIDIA / CUDA**

- `smoke`：采集 3、通过 3、失败 0、跳过 0；硬件 NVIDIA GeForce RTX 4090 (probe)；commit `917da9cd03b4`
- `models`：采集 6、通过 6、失败 0、跳过 0；硬件 NVIDIA GeForce RTX 4090 (probe)；commit `917da9cd03b4`

**官方套件 / Ascend**

- `smoke`：采集 3、通过 3、失败 0、跳过 0；硬件 Ascend 910B3 (probe)；commit `917da9cd03b4`

<a id="quantize-llama-4"></a>

## LLaMA 量化（quantize_）

上游示例: [`examples/quantize_llama_4.py`](https://github.com/pytorch/ao/blob/917da9cd03b4f7c3653987b7cd73d1beeb1b5807/examples/quantize_llama_4.py)

| 设备 | 结果 | 验证范围与限制 |
| --- | --- | --- |
| CPU | 阻塞 | AMD EPYC 7543 实测（固定提交 f0e862552）：官方 smoke（1/1 CPU 适用节点，2 个 CUDA 限定节点不适用）与 models（3/3）套件通过，examples/minimal.py 仿射量化原语在 CPU 上通过；官方 examples/quantize_llama_4.py 仍依赖 CUDA 版 mslk（torch.ops.load_library 不可用）、jittor-compat 尚未覆盖的 quantize_ 张量包装子类接口及受限的 meta-llama/Llama-4-Scout-17B-16E-Instruct 权重。 |
| NVIDIA / CUDA | 阻塞 | NVIDIA GeForce RTX 4090 实测（固定提交 f0e862552，真 Jittor 运行时 issubclass(torch.Tensor, jt.Var)=True、无原生 torch._C）：`import torchao`、官方 smoke（3/3）与 models（6/6，含 CPU/CUDA 前向）套件以及 examples/minimal.py 仿射量化原语在 cuda:0 全部通过（上游 test_quant_primitives.py 快速子集 11/23 通过，其余因缺 torch.ops.quantized_decomposed 等失败）。官方 examples/quantize_llama_4.py 在未装 mslk 时执行 --help 于 `import mslk` 报 ModuleNotFoundError（退出码 1）；在隔离 overlay 安装官方 mslk 1.4.0+cu132（SHA-256 499d1dbe8dfa）后，固定 Jittor f0e862552 在 mslk 调用 torch.ops.load_library 加载 mslk.so 时明确报 ImportError（jittor-compat 不支持加载编译态 Torch C++ 扩展）。此外 quantize_() 工作流（如 Int8WeightOnlyConfig）在固定 compat 中缺少 torch.nn.modules.linear.NonDynamicallyQuantizableLinear 与 torch.Tensor._make_wrapper_subclass，且本环境无受限的 meta-llama/Llama-4-Scout-17B-16E-Instruct 权重（匿名镜像请求返回 HTTP 401，直连 Hugging Face 握手重置）。 |
| AMD / ROCm | 不适用 | ROCm 不在本仓范围内 |
| Ascend | 阻塞 | Ascend 910B3 实测：`import torchao`（0.18.0 源码 pin）在本 shim 下可完成，官方 smoke 套件 3/3 通过；固定上游的 quantize_llama_4.py 在固定 Jittor 环境与原生 PyTorch 环境运行 --help 时均在 import mslk 处报 ModuleNotFoundError。固定 Jittor 运行退出码为 1，尚未进入模型加载。本机无该脚本指定的 meta-llama/Llama-4-Scout-17B-16E-Instruct 权重，匿名配置请求返回 HTTP 403。随后从 MSLK v1.4.0（8345c2f073733dcb6ba83075134a822dc068c0ce）构建仅含 Python 的 wheel。原生 torch_npu 运行脚本 --help 成功，BF16 bmm 在 Ascend 910B3 上通过，对脚本所需的 f8f8bf16_rowwise_batched 算子进行查找时返回 AttributeError。固定 Jittor 使用同一 wheel 时，脚本在导入 mslk.conv 所需的 torch._utils_internal 处失败。 |
