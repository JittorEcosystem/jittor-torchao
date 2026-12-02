# Validation

[中文](validation.md) · [English](validation.en.md)

Sections follow the order in the support table. Each section records device status, validation scope, run evidence and blockers.

[Feature and hardware support](support.en.md) · [Acceptance and reproduction](testing.en.md)

<a id="unit-tests"></a>

## Upstream unit tests

Recorded host: 10 passed, 0 skipped (`python tools/run_host_tests.py`). Pins, the task/scope model, the upstream snapshot and packaging only; no device acceptance.

| Device | Result |
| --- | --- |
| CPU | Passed |
| NVIDIA / CUDA | Passed |
| AMD / ROCm | Unverified |
| Ascend | Unverified |

**Official suites / CPU**

- `smoke`: 1 collected, 1 passed, 0 failed, 0 skipped; hardware AMD EPYC 9554 64-Core Processor (probe); commit `917da9cd03b4`
  not applicable: upstream.snapshot.test.test_lean_import.TestLeanImport::test_torchao_import_does_not_initialize_cuda - upstream guards this node with @unittest.skipIf(not torch.cuda.is_available()); not applicable on CPU without a GPU
  not applicable: upstream.snapshot.test.test_lean_import.TestLeanImport::test_torchao_import_is_fork_safe - upstream guards this node with @unittest.skipIf(not torch.cuda.is_available()); not applicable on CPU without a GPU
- `models`: 3 collected, 3 passed, 0 failed, 0 skipped; hardware AMD EPYC 9554 64-Core Processor (probe); commit `917da9cd03b4`
- `quant_primitives`: 24 collected, 24 passed, 0 failed, 0 skipped; hardware AMD EPYC 9554 64-Core Processor (probe); commit `917da9cd03b4`
- `base_tensor`: 9 collected, 9 passed, 0 failed, 0 skipped; hardware AMD EPYC 9554 64-Core Processor (probe); commit `917da9cd03b4`
- `int8_kernels`: 2 collected, 2 passed, 0 failed, 0 skipped; hardware AMD EPYC 9554 64-Core Processor (probe); commit `917da9cd03b4`
  not applicable: upstream.snapshot.test.quantization.quantize_.workflows.int8.test_int8_kernels.TestIntScaledMatmul::test_int_scaled_mm_0_cuda - upstream parametrizes device='cuda' and calls self.skipTest when CUDA is unavailable; not applicable on CPU without a GPU
  not applicable: upstream.snapshot.test.quantization.quantize_.workflows.int8.test_int8_kernels.TestIntScaledMatmul::test_int_scaled_mm_2_cuda - upstream parametrizes device='cuda' and calls self.skipTest when CUDA is unavailable; not applicable on CPU without a GPU

**Official suites / NVIDIA / CUDA**

- `smoke`: 3 collected, 3 passed, 0 failed, 0 skipped; hardware NVIDIA GeForce RTX 4090 (probe); commit `917da9cd03b4`
- `models`: 6 collected, 6 passed, 0 failed, 0 skipped; hardware NVIDIA GeForce RTX 4090 (probe); commit `917da9cd03b4`
- `quant_primitives`: 24 collected, 24 passed, 0 failed, 0 skipped; hardware NVIDIA GeForce RTX 4090 (probe); commit `917da9cd03b4`
- `base_tensor`: 9 collected, 9 passed, 0 failed, 0 skipped; hardware NVIDIA GeForce RTX 4090 (probe); commit `917da9cd03b4`
- `base_tensor_accel`: 3 collected, 3 passed, 0 failed, 0 skipped; hardware NVIDIA GeForce RTX 4090 (probe); commit `917da9cd03b4`
- `int8_kernels`: 4 collected, 4 passed, 0 failed, 0 skipped; hardware NVIDIA GeForce RTX 4090 (probe); commit `917da9cd03b4`

<a id="quantize-llama-4"></a>

## LLaMA quantisation with quantize_

Upstream example: [`examples/quantize_llama_4.py`](https://github.com/pytorch/ao/blob/917da9cd03b4f7c3653987b7cd73d1beeb1b5807/examples/quantize_llama_4.py)

| Device | Result | Scope and limitations |
| --- | --- | --- |
| CPU | Blocked | Measured on AMD EPYC 9554 (pinned 062d595e9d62, genuine Jittor runtime issubclass(torch.Tensor, jt.Var)=True, no native torch._C): all 39/39 selected official suite nodes pass—smoke (1/1 CPU-applicable; 2 CUDA-guarded N/A), models (3/3), quant_primitives (24/24), base_tensor (9/9, TorchAOBaseTensor wrapper-subclass & dispatch protocol), and int8_kernels (2/2 CPU-applicable; 2 CUDA-guarded N/A), with fallback 0 -> 0. Without a GPU, torch.accelerator.is_available() now returns False (current_accelerator() is cpu), and running full test/test_utils.py passes 9/9 while cleanly skipping all 3 GPU-guarded base_tensor_accel nodes. Both examples/minimal.py and tools/verify_quantize_workflows.py pass end-to-end torchao.quantize_() workflows (Int8WeightOnlyConfig PerRow on Linear/MLP/TransformerBlock/BF16 and nn.Embedding, Int8WeightOnlyConfig(PerGroup(32)), Int8DynamicActivationInt8WeightConfig A8W8, IntxWeightOnlyConfig(int4, PerGroup(32)), 1.87x–3.75x compression, plus slicing/clone/contiguous/copy_/dequantize/deepcopy/pickle state_dict round-trip, fallback 0 -> 0), matching isolated native PyTorch 2.11.0 + torchao v0.18.0 bit-for-bit on qdata and scale across all 8 configs (FP32 output max_abs_err <= 8.6e-6; BF16 1 ULP). Newly unblocked in 062d595e9d62: torch.save/torch.load(weights_only=True, map_location='cpu') and Module.load_state_dict(assign=True/False) preserve Int8Tensor and IntxUnpackedToInt8Tensor wrapper subclasses and nn.Parameter identity with 0.0 numerical diff; CPU aten._convert_weight_to_int4pack_for_cpu/_weight_int4pack_mm_for_cpu pass (max_abs_err 0.0039062 / 1 BF16 ULP vs native PyTorch 2.11.0 CPU); AdamW8bit/AdamW4bit construction and add_param_group succeed while step() honestly reaches torch.compile(fullgraph=True) refused by strict stub_policy. Official examples/quantize_llama_4.py remains blocked by CUDA mslk (torch.ops.load_library unsupported), Float8DynamicActivationFloat8WeightConfig (sm>=8.9 guard / metadata-only float8_e4m3fn), and the gated meta-llama/Llama-4-Scout-17B-16E-Instruct weights; separately probed remaining blockers are Int4WeightOnlyConfig(PLAIN/PRESHUFFLED) (requires mslk) and AdamW8bit/AdamW4bit step() (torch.compile(fullgraph=True)). |
| NVIDIA / CUDA | Blocked | Measured on NVIDIA GeForce RTX 4090 (pinned 062d595e9d62, CUDA 13, genuine Jittor runtime issubclass(torch.Tensor, jt.Var)=True, no native torch._C): `import torchao` and all 49/49 selected official suite nodes pass—smoke (3/3), models (6/6, CPU+CUDA forward), quant_primitives (24/24), base_tensor (9/9), base_tensor_accel (3/3, accelerator .to() round-trip and detach/alias/clone/contiguous/copy_), and int8_kernels (4/4, torch._int_mm and out_dtype), with fallback 0 -> 0. Both examples/minimal.py and tools/verify_quantize_workflows.py pass end-to-end torchao.quantize_() workflows on CUDA (fallback 0 -> 0): Int8WeightOnlyConfig PerRow (Linear 44.78 dB / 3.56x, MLP 41.25 dB / 3.66x, TransformerBlock 36.38 dB / 3.75x, BF16 MLP 40.15 dB / 1.87x, nn.Embedding 44.40 dB / 3.71x), Int8WeightOnlyConfig(PerGroup(32)) (41.99 dB / 3.36x), Int8DynamicActivationInt8WeightConfig A8W8 (38.11 dB / 3.66x), IntxWeightOnlyConfig(int4, PerGroup(32)) (IntxUnpackedToInt8Tensor, 17.86 dB / 3.36x), plus newly unblocked mslk-free Int4WeightOnlyConfig(group_size=32, Int4PackingFormat.TILE_PACKED_TO_4D) (Int4TilePackedTo4dTensor, BF16 Linear 1024->512 22.02 dB vs native 22.03 dB / 3.193x compression, BF16 MLP 1024->1024->1024 19.03 dB vs native 19.03 dB / 3.193x compression, including dim=0/dim=1 slicing), torch.save/torch.load(weights_only=True, map_location='cpu'/'cuda') and load_state_dict(assign=True/False) preserving Int8Tensor, IntxUnpackedToInt8Tensor, and Int4TilePackedTo4dTensor with nn.Parameter identity (0.0 numerical diff), plus clone/contiguous/copy_/dequantize/deepcopy/cross-device round-trip (round-trip err 0.0, CPU vs CUDA <= 1e-6). Against isolated native PyTorch 2.11.0+cu126 + torchao v0.18.0 on the same GPU: BF16 Int8 MLP matches with 0.0 error on qdata and outputs, all Int8 scales and Int4 TILE_PACKED_TO_4D scale_and_zero match with 0.0 error (Intx <= 1e-8), Int4 TILE_PACKED_TO_4D qdata matches shape/dtype with BF16 output max_abs_err 0.03125 (Linear) / 0.25 (2-layer MLP; mean_abs_err 0.0019 / 0.0236), FP32 qdata differs by <= 1 bin at rounding ties, and SQNR agrees within <= 0.28 dB (<= 0.01 dB on Int4 TILE_PACKED_TO_4D). AdamW8bit/AdamW4bit construction and add_param_group are unblocked while step() honestly reaches torch.compile(fullgraph=True) refused by strict stub_policy. Official examples/quantize_llama_4.py remains blocked by mslk (ModuleNotFoundError without mslk; ImportError at torch.ops.load_library for mslk.so with official mslk 1.4.0+cu132 in an isolated overlay), Float8DynamicActivationFloat8WeightConfig (passes the sm>=8.9 check and stops at metadata-only torch.float8_e4m3fn), and absence of the gated meta-llama/Llama-4-Scout-17B-16E-Instruct checkpoint; separately probed remaining blockers are Int4WeightOnlyConfig(PLAIN/PRESHUFFLED) (requires mslk) and AdamW8bit/AdamW4bit step() (torch.compile(fullgraph=True)). |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Blocked | Not yet re-verified on the current pin 062d595e9d62 (recorded below from the prior pin f0e8625527aa on Ascend 910B3): `import torchao` (0.18.0 source pin) completed under the shim and the official smoke suite passed 3/3. With --help, the pinned quantize_llama_4.py raised ModuleNotFoundError at import mslk in both the pinned Jittor and native PyTorch environments. The pinned Jittor run exited with status 1 before loading the model. The requested meta-llama/Llama-4-Scout-17B-16E-Instruct checkpoint was absent locally, and an unauthenticated request for its configuration returned HTTP 403. A follow-up built the Python-only wheel from MSLK v1.4.0 (8345c2f073733dcb6ba83075134a822dc068c0ce). With this wheel, native torch_npu completed the script's --help and ran BF16 bmm on an Ascend 910B3, while looking up the required f8f8bf16_rowwise_batched operator raised AttributeError. With the same wheel, pinned Jittor failed on the torch._utils_internal import required by mslk.conv. |
