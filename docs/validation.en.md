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

**Official suites / NVIDIA / CUDA**

- `smoke`: 3 collected, 3 passed, 0 failed, 0 skipped; hardware NVIDIA GeForce RTX 4090 (probe); commit `917da9cd03b4`
- `models`: 6 collected, 6 passed, 0 failed, 0 skipped; hardware NVIDIA GeForce RTX 4090 (probe); commit `917da9cd03b4`
- `quant_primitives`: 24 collected, 24 passed, 0 failed, 0 skipped; hardware NVIDIA GeForce RTX 4090 (probe); commit `917da9cd03b4`

<a id="quantize-llama-4"></a>

## LLaMA quantisation with quantize_

Upstream example: [`examples/quantize_llama_4.py`](https://github.com/pytorch/ao/blob/917da9cd03b4f7c3653987b7cd73d1beeb1b5807/examples/quantize_llama_4.py)

| Device | Result | Scope and limitations |
| --- | --- | --- |
| CPU | Blocked | Measured on AMD EPYC 9554 (pinned dd7540eca7a6): the official smoke (1/1 CPU-applicable node; 2 CUDA-guarded nodes not applicable), models (3/3), and quant_primitives (24/24, covering PerChannelMinMaxObserver, all 9 torch.ops.quantized_decomposed.* ops, and unique(dim=-1), fallback 0 -> 0) suites pass, and examples/minimal.py affine quantization primitives pass on CPU (fallback 0 -> 0). NonDynamicallyQuantizableLinear, PerChannelMinMaxObserver, and quantized_decomposed are now present in dd7540eca7a6; the official examples/quantize_llama_4.py remains blocked by CUDA mslk (torch.ops.load_library unavailable), missing Tensor._make_wrapper_subclass + __torch_dispatch__ wrapper-subclass support in jittor-compat, and the gated meta-llama/Llama-4-Scout-17B-16E-Instruct weights. |
| NVIDIA / CUDA | Blocked | Measured on NVIDIA GeForce RTX 4090 (pinned dd7540eca7a6, CUDA 13, genuine Jittor runtime issubclass(torch.Tensor, jt.Var)=True, no native torch._C): `import torchao`, the official smoke (3/3), models (6/6, CPU+CUDA forward), and quant_primitives (24/24, covering bit-exact float16 PerChannelMinMaxObserver, all 9 torch.ops.quantized_decomposed.* ops, and non-contiguous unique(dim=-1), fallback 0 -> 0; the remaining 4 upstream nodes hit metadata-only float8_e4m3fn, a GPU allocator heuristic, and reshape error wording) suites, plus examples/minimal.py affine quantization primitives on cuda:0 (fallback 0 -> 0), all pass. NonDynamicallyQuantizableLinear, PerChannelMinMaxObserver, and quantized_decomposed are now present in dd7540eca7a6. Without mslk, `examples/quantize_llama_4.py --help` exits 1 with ModuleNotFoundError at `import mslk`; with the official mslk 1.4.0+cu132 wheel in an isolated overlay, mslk stops when calling torch.ops.load_library for mslk.so with ImportError (compiled Torch C++ extensions are unsupported by jittor-compat). Additionally, quantize_() workflows (e.g. Int8WeightOnlyConfig) now pass the NonDynamicallyQuantizableLinear check and stop at missing torch.Tensor._make_wrapper_subclass + __torch_dispatch__, and the gated meta-llama/Llama-4-Scout-17B-16E-Instruct checkpoint is absent locally. |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Blocked | Not yet re-verified on the current pin dd7540eca7a6 (recorded below from the prior pin f0e8625527aa on Ascend 910B3): `import torchao` (0.18.0 source pin) completed under the shim and the official smoke suite passed 3/3. With --help, the pinned quantize_llama_4.py raised ModuleNotFoundError at import mslk in both the pinned Jittor and native PyTorch environments. The pinned Jittor run exited with status 1 before loading the model. The requested meta-llama/Llama-4-Scout-17B-16E-Instruct checkpoint was absent locally, and an unauthenticated request for its configuration returned HTTP 403. A follow-up built the Python-only wheel from MSLK v1.4.0 (8345c2f073733dcb6ba83075134a822dc068c0ce). With this wheel, native torch_npu completed the script's --help and ran BF16 bmm on an Ascend 910B3, while looking up the required f8f8bf16_rowwise_batched operator raised AttributeError. With the same wheel, pinned Jittor failed on the torch._utils_internal import required by mslk.conv. |
