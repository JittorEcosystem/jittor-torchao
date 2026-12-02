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
| Ascend | 未验证 |

**官方套件 / CPU**

- `smoke`：采集 1、通过 1、失败 0、跳过 0；硬件 AMD EPYC 9554 64-Core Processor (probe)；commit `917da9cd03b4`
  不适用：upstream.snapshot.test.test_lean_import.TestLeanImport::test_torchao_import_does_not_initialize_cuda — 官方测试以 @unittest.skipIf(not torch.cuda.is_available()) 限定仅在 CUDA 设备运行，无 GPU 的 CPU 环境不适用
  不适用：upstream.snapshot.test.test_lean_import.TestLeanImport::test_torchao_import_is_fork_safe — 官方测试以 @unittest.skipIf(not torch.cuda.is_available()) 限定仅在 CUDA 设备运行，无 GPU 的 CPU 环境不适用
- `models`：采集 3、通过 3、失败 0、跳过 0；硬件 AMD EPYC 9554 64-Core Processor (probe)；commit `917da9cd03b4`
- `quant_primitives`：采集 24、通过 24、失败 0、跳过 0；硬件 AMD EPYC 9554 64-Core Processor (probe)；commit `917da9cd03b4`
- `base_tensor`：采集 9、通过 9、失败 0、跳过 0；硬件 AMD EPYC 9554 64-Core Processor (probe)；commit `917da9cd03b4`
- `int8_kernels`：采集 2、通过 2、失败 0、跳过 0；硬件 AMD EPYC 9554 64-Core Processor (probe)；commit `917da9cd03b4`
  不适用：upstream.snapshot.test.quantization.quantize_.workflows.int8.test_int8_kernels.TestIntScaledMatmul::test_int_scaled_mm_0_cuda — 官方测试参数 device='cuda' 并在无 GPU 时调用 self.skipTest，无 GPU 的 CPU 环境不适用
  不适用：upstream.snapshot.test.quantization.quantize_.workflows.int8.test_int8_kernels.TestIntScaledMatmul::test_int_scaled_mm_2_cuda — 官方测试参数 device='cuda' 并在无 GPU 时调用 self.skipTest，无 GPU 的 CPU 环境不适用

**官方套件 / NVIDIA / CUDA**

- `smoke`：采集 3、通过 3、失败 0、跳过 0；硬件 NVIDIA GeForce RTX 4090 (probe)；commit `917da9cd03b4`
- `models`：采集 6、通过 6、失败 0、跳过 0；硬件 NVIDIA GeForce RTX 4090 (probe)；commit `917da9cd03b4`
- `quant_primitives`：采集 24、通过 24、失败 0、跳过 0；硬件 NVIDIA GeForce RTX 4090 (probe)；commit `917da9cd03b4`
- `base_tensor`：采集 9、通过 9、失败 0、跳过 0；硬件 NVIDIA GeForce RTX 4090 (probe)；commit `917da9cd03b4`
- `base_tensor_accel`：采集 3、通过 3、失败 0、跳过 0；硬件 NVIDIA GeForce RTX 4090 (probe)；commit `917da9cd03b4`
- `int8_kernels`：采集 4、通过 4、失败 0、跳过 0；硬件 NVIDIA GeForce RTX 4090 (probe)；commit `917da9cd03b4`

<a id="quantize-llama-4"></a>

## LLaMA 量化（quantize_）

上游示例: [`examples/quantize_llama_4.py`](https://github.com/pytorch/ao/blob/917da9cd03b4f7c3653987b7cd73d1beeb1b5807/examples/quantize_llama_4.py)

| 设备 | 结果 | 验证范围与限制 |
| --- | --- | --- |
| CPU | 阻塞 | AMD EPYC 9554 实测（固定提交 062d595e9d62，真 Jittor 运行时 issubclass(torch.Tensor, jt.Var)=True、无原生 torch._C）：官方 smoke（1/1 CPU 适用；2 个 CUDA 限定节点不适用）、models（3/3）、quant_primitives（24/24）、base_tensor（9/9，验证 TorchAOBaseTensor 包装子类与两层分发协议）与 int8_kernels（2/2 CPU 适用；2 个 CUDA 节点不适用）共 39/39 选定节点全部通过（fallback 0 -> 0）；无 GPU 时 torch.accelerator.is_available() 正确返回 False（current_accelerator() 为 cpu），整文件运行 test/test_utils.py 通过 9/9 并干净跳过全部 3 个 GPU 限定 base_tensor_accel 节点。examples/minimal.py 与 tools/verify_quantize_workflows.py 端到端 torchao.quantize_() 工作流（Int8WeightOnlyConfig PerRow 于 Linear/MLP/TransformerBlock/BF16 与 nn.Embedding、Int8WeightOnlyConfig(PerGroup(32))、Int8DynamicActivationInt8WeightConfig A8W8、IntxWeightOnlyConfig(int4, PerGroup(32))，压缩比 1.87x–3.75x，含切片/clone/contiguous/copy_/dequantize/deepcopy/pickle state_dict 往返）全部通过（fallback 0 -> 0），与隔离原生 PyTorch 2.11.0 + torchao v0.18.0 对拍在全部 8 项配置上 qdata 与 scale 逐位一致（误差 0，FP32 输出最大差 <= 8.6e-6，BF16 差 1 ULP）。062d595e9d62 新增解除：torch.save/torch.load(weights_only=True, map_location='cpu') 与 Module.load_state_dict(assign=True/False) 完整保留 Int8Tensor 与 IntxUnpackedToInt8Tensor 包装子类及 nn.Parameter 身份（往返输出误差 0.0）；CPU aten._convert_weight_to_int4pack_for_cpu/_weight_int4pack_mm_for_cpu 实测通过（与原生 PyTorch 2.11.0 CPU 最大差 0.0039062，1 BF16 ULP）；AdamW8bit/AdamW4bit 构造与 add_param_group 已解除阻塞，step() 现诚实触达严格 stub_policy 拒绝的 torch.compile(fullgraph=True)。官方 examples/quantize_llama_4.py 仍受限于 CUDA 版 mslk（torch.ops.load_library 不可用）、Float8DynamicActivationFloat8WeightConfig（CPU 触发 sm>=8.9 门禁 / float8_e4m3fn 仅元数据 dtype）与受限的 meta-llama/Llama-4-Scout-17B-16E-Instruct 权重；另实测 Int4WeightOnlyConfig(PLAIN/PRESHUFFLED) 仍需 mslk，AdamW8bit/AdamW4bit step() 受限于 torch.compile(fullgraph=True)。 |
| NVIDIA / CUDA | 阻塞 | NVIDIA GeForce RTX 4090 实测（固定提交 062d595e9d62，CUDA 13，真 Jittor 运行时 issubclass(torch.Tensor, jt.Var)=True、无原生 torch._C）：`import torchao` 与官方 smoke（3/3）、models（6/6，含 CPU/CUDA 前向）、quant_primitives（24/24）、base_tensor（9/9）、base_tensor_accel（3/3，含跨设备 .to(accelerator)->.to(cpu) 与 detach/alias/clone/contiguous/copy_）和 int8_kernels（4/4，含 torch._int_mm 与 out_dtype）共 49/49 选定节点全部通过（fallback 0 -> 0）。examples/minimal.py 与 tools/verify_quantize_workflows.py 端到端 torchao.quantize_() 工作流在 CUDA 全部通过（fallback 0 -> 0）：Int8WeightOnlyConfig PerRow（Linear 44.78 dB / 3.56x、MLP 41.25 dB / 3.66x、TransformerBlock 36.38 dB / 3.75x、BF16 MLP 40.15 dB / 1.87x、nn.Embedding 44.40 dB / 3.71x）、Int8WeightOnlyConfig(PerGroup(32))（41.99 dB / 3.36x）、Int8DynamicActivationInt8WeightConfig A8W8（38.11 dB / 3.66x）、IntxWeightOnlyConfig(int4, PerGroup(32))（IntxUnpackedToInt8Tensor，17.86 dB / 3.36x），以及 062d595e9d62 新增解除的免 mslk Int4WeightOnlyConfig(group_size=32, Int4PackingFormat.TILE_PACKED_TO_4D)（Int4TilePackedTo4dTensor，BF16 Linear 1024->512 22.02 dB vs 原生 22.03 dB / 3.193x 压缩、BF16 MLP 1024->1024->1024 19.03 dB vs 原生 19.03 dB / 3.193x 压缩，含 dim=0/dim=1 切片），以及全部 3 类包装子类（Int8Tensor、IntxUnpackedToInt8Tensor、Int4TilePackedTo4dTensor）的 torch.save/torch.load(weights_only=True, map_location='cpu'/'cuda') 与 load_state_dict(assign=True/False) 往返（保留包装子类与 nn.Parameter 身份，数值差 0.0）和切片/clone/contiguous/copy_/dequantize/deepcopy/跨设备往返（往返差 0.0、CPU vs CUDA <= 1e-6）。与隔离原生 PyTorch 2.11.0+cu126 + torchao v0.18.0 在同卡对拍：BF16 Int8 MLP 输出与 qdata 误差 0.0，全部 Int8 scale 与 Int4 TILE_PACKED_TO_4D scale_and_zero 误差 0.0（Intx <= 1e-8），Int4 TILE_PACKED_TO_4D qdata 形状/dtype 一致且 BF16 输出最大差 0.03125（Linear）/ 0.25（两层 MLP，均差 0.0019 / 0.0236），FP32 qdata 差 <= 1 bin（舍入边界），全部配置 SQNR 与原生 CUDA 偏差 <= 0.28 dB（Int4 TILE_PACKED_TO_4D <= 0.01 dB）。AdamW8bit/AdamW4bit 构造与 add_param_group 已解除阻塞，step() 现诚实触达严格 stub_policy 拒绝的 torch.compile(fullgraph=True)。官方 examples/quantize_llama_4.py 仍阻塞在 mslk（未装时报 ModuleNotFoundError，隔离 overlay 安装官方 mslk 1.4.0+cu132 后调用 torch.ops.load_library 加载 mslk.so 报 ImportError）、Float8DynamicActivationFloat8WeightConfig（通过 sm>=8.9 检查后阻塞于 torch.float8_e4m3fn 仅元数据 dtype）以及本环境无受限的 meta-llama/Llama-4-Scout-17B-16E-Instruct 权重；另实测 Int4WeightOnlyConfig(PLAIN/PRESHUFFLED) 仍需 mslk，AdamW8bit/AdamW4bit step() 受限于 torch.compile(fullgraph=True)。 |
| AMD / ROCm | 不适用 | ROCm 不在本仓范围内 |
| Ascend | 阻塞 | 尚未在当前固定提交 062d595e9d62 上复测（以下为此前固定提交 f0e8625527aa 在 Ascend 910B3 上的实测记录）：`import torchao`（0.18.0 源码 pin）在本 shim 下可完成，官方 smoke 套件 3/3 通过；固定上游的 quantize_llama_4.py 在固定 Jittor 环境与原生 PyTorch 环境运行 --help 时均在 import mslk 处报 ModuleNotFoundError。固定 Jittor 运行退出码为 1，尚未进入模型加载。本机无该脚本指定的 meta-llama/Llama-4-Scout-17B-16E-Instruct 权重，匿名配置请求返回 HTTP 403。随后从 MSLK v1.4.0（8345c2f073733dcb6ba83075134a822dc068c0ce）构建仅含 Python 的 wheel。原生 torch_npu 运行脚本 --help 成功，BF16 bmm 在 Ascend 910B3 上通过，对脚本所需的 f8f8bf16_rowwise_batched 算子进行查找时返回 AttributeError。固定 Jittor 使用同一 wheel 时，脚本在导入 mslk.conv 所需的 torch._utils_internal 处失败。 |
