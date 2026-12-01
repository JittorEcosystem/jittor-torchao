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
| Ascend | Passed |

**Official suites / CPU**

- `smoke`: 1 collected, 1 passed, 0 failed, 0 skipped; hardware AMD EPYC 7543 32-Core Processor (probe); commit `917da9cd03b4`
  not applicable: upstream.snapshot.test.test_lean_import.TestLeanImport::test_torchao_import_does_not_initialize_cuda - upstream guards this node with @unittest.skipIf(not torch.cuda.is_available()); not applicable on CPU without a GPU
  not applicable: upstream.snapshot.test.test_lean_import.TestLeanImport::test_torchao_import_is_fork_safe - upstream guards this node with @unittest.skipIf(not torch.cuda.is_available()); not applicable on CPU without a GPU
- `models`: 3 collected, 3 passed, 0 failed, 0 skipped; hardware AMD EPYC 7543 32-Core Processor (probe); commit `917da9cd03b4`

**Official suites / NVIDIA / CUDA**

- `smoke`: 3 collected, 3 passed, 0 failed, 0 skipped; hardware NVIDIA GeForce RTX 4090 (probe); commit `917da9cd03b4`
- `models`: 6 collected, 6 passed, 0 failed, 0 skipped; hardware NVIDIA GeForce RTX 4090 (probe); commit `917da9cd03b4`

**Official suites / Ascend**

- `smoke`: 3 collected, 3 passed, 0 failed, 0 skipped; hardware Ascend 910B3 (probe); commit `917da9cd03b4`

<a id="quantize-llama-4"></a>

## LLaMA quantisation with quantize_

Upstream example: [`examples/quantize_llama_4.py`](https://github.com/pytorch/ao/blob/917da9cd03b4f7c3653987b7cd73d1beeb1b5807/examples/quantize_llama_4.py)

| Device | Result | Scope and limitations |
| --- | --- | --- |
| CPU | Blocked | Measured on AMD EPYC 7543 (pinned f0e862552): the official smoke (1/1 CPU-applicable node; 2 CUDA-guarded nodes not applicable) and models (3/3) suites pass, and examples/minimal.py affine quantization primitives pass on CPU. The official examples/quantize_llama_4.py still requires CUDA mslk (torch.ops.load_library unavailable), missing jittor-compat tensor-subclass hooks for quantize_, and the gated meta-llama/Llama-4-Scout-17B-16E-Instruct weights. |
| NVIDIA / CUDA | Blocked | Measured on NVIDIA GeForce RTX 4090 (pinned f0e862552, genuine Jittor runtime issubclass(torch.Tensor, jt.Var)=True, no native torch._C): `import torchao`, the official smoke (3/3) and models (6/6, CPU+CUDA forward) suites, and examples/minimal.py affine quantization primitives on cuda:0 all pass (11/23 fast test_quant_primitives.py subset pass; remaining failures lack torch.ops.quantized_decomposed and friends). Without mslk, `examples/quantize_llama_4.py --help` exits 1 with ModuleNotFoundError at `import mslk`. With the official mslk 1.4.0+cu132 wheel (SHA-256 499d1dbe8dfa) in an isolated overlay, pinned Jittor f0e862552 stops when mslk calls torch.ops.load_library for mslk.so with ImportError (compiled Torch extensions are unsupported by jittor-compat). Additionally, quantize_() workflows (e.g. Int8WeightOnlyConfig) hit missing torch.nn.modules.linear.NonDynamicallyQuantizableLinear and torch.Tensor._make_wrapper_subclass in pinned jittor-compat, and the gated meta-llama/Llama-4-Scout-17B-16E-Instruct checkpoint is absent locally (unauthenticated mirror returns HTTP 401; direct Hugging Face TLS reset). |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Blocked | Measured on Ascend 910B3: `import torchao` (0.18.0 source pin) completes under the shim and the official smoke suite passes 3/3. With --help, the pinned quantize_llama_4.py raised ModuleNotFoundError at import mslk in both the pinned Jittor and native PyTorch environments. The pinned Jittor run exited with status 1 before loading the model. The requested meta-llama/Llama-4-Scout-17B-16E-Instruct checkpoint is absent locally, and an unauthenticated request for its configuration returned HTTP 403. A follow-up built the Python-only wheel from MSLK v1.4.0 (8345c2f073733dcb6ba83075134a822dc068c0ce). With this wheel, native torch_npu completed the script's --help and ran BF16 bmm on an Ascend 910B3. Looking up the required f8f8bf16_rowwise_batched operator raised AttributeError. With the same wheel, pinned Jittor failed on the torch._utils_internal import required by mslk.conv. |
