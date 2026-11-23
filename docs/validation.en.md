# Validation

[中文](validation.md) · [English](validation.en.md)

Sections follow the order in the support table. Each section records device status, validation scope, run evidence and blockers.

[Feature and hardware support](support.en.md) · [Acceptance and reproduction](testing.en.md)

<a id="unit-tests"></a>

## Upstream unit tests

Recorded host: 10 passed, 0 skipped (`python tools/run_host_tests.py`). Pins, the task/scope model, the upstream snapshot and packaging only; no device acceptance.

| Device | Result |
| --- | --- |
| CPU | Unverified |
| NVIDIA / CUDA | Unverified |
| AMD / ROCm | Unverified |
| Ascend | Passed |

**Official suites / Ascend**

- `smoke`: 3 collected, 3 passed, 0 failed, 0 skipped; hardware Ascend 910B3 (probe); commit `917da9cd03b4`

<a id="quantize-llama-4"></a>

## LLaMA quantisation with quantize_

Upstream example: [`examples/quantize_llama_4.py`](https://github.com/pytorch/ao/blob/917da9cd03b4f7c3653987b7cd73d1beeb1b5807/examples/quantize_llama_4.py)

| Device | Result | Scope and limitations |
| --- | --- | --- |
| CPU | Blocked | The official lean-import suite passes 3/3 on Ascend; the quantisation examples still need Triton/C++ kernels |
| NVIDIA / CUDA | Blocked | The locked framework imported TorchAO on RTX 4090. With the official mslk 1.4.0+cu132 wheel installed in an isolated environment, native PyTorch passed the stock example's --help and an FP8 row quantization check on the same device. Integrated Jittor 10ba0dd8 stopped while loading mslk.so because the libtorch C++ extension ABI is unavailable. Slurm job 195058. Full quantization also requires access to the gated Llama-4-Scout weights. |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Blocked | Measured on Ascend 910B3: `import torchao` (0.18.0 source pin) completes under the shim and the official smoke suite passes 3/3. With --help, the pinned quantize_llama_4.py raised ModuleNotFoundError at import mslk in both the pinned Jittor and native PyTorch environments. The pinned Jittor run exited with status 1 before loading the model. The requested meta-llama/Llama-4-Scout-17B-16E-Instruct checkpoint is absent locally, and an unauthenticated request for its configuration returned HTTP 403. A follow-up built the Python-only wheel from MSLK v1.4.0 (8345c2f073733dcb6ba83075134a822dc068c0ce). With this wheel, native torch_npu completed the script's --help and ran BF16 bmm on an Ascend 910B3. Looking up the required f8f8bf16_rowwise_batched operator raised AttributeError. With the same wheel, pinned Jittor failed on the torch._utils_internal import required by mslk.conv. |
