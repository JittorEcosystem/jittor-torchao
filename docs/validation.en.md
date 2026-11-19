# Validation

[中文](validation.md) · [English](validation.en.md)

Rendered from the same scope and evidence as the support table; every task has a fixed section.

[支持范围](support.md) · [测试说明](testing.md)

<a id="unit-tests"></a>

## Unit tests

Recorded host: 10 passed, 0 skipped (`python tools/run_host_tests.py`). Pins, the task/scope model, the upstream snapshot and packaging only; no device acceptance.

| Device | Result |
| --- | --- |
| CPU | Unverified |
| NVIDIA / CUDA | Unverified |
| AMD / ROCm | Unverified |
| Ascend | Verified |

**Official suites / Ascend**

- `smoke`: 3 collected, 3 passed, 0 failed, 0 skipped; hardware Ascend 910B3 (probe); commit `917da9cd03b4`

<a id="quantize-llama-4"></a>

## LLaMA quantisation with quantize_

Upstream example: [`examples/quantize_llama_4.py`](https://github.com/pytorch/ao/blob/917da9cd03b4f7c3653987b7cd73d1beeb1b5807/examples/quantize_llama_4.py)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Blocked | The official lean-import suite passes 3/3 on Ascend; the quantisation examples still need Triton/C++ kernels |
| NVIDIA / CUDA | Blocked | TorchAO 0.18.0 imported with the pinned Jittor compatibility frontend active in the RTX 4090 environment. The quantization example also needs mslk 1.0 or later and the gated Llama-4-Scout checkpoint. The environment lacks mslk and a cached checkpoint. The official CUDA 13 index provides mslk, and the released model has 50 weight shards totaling about 217 GB. Authenticated checkpoint access could not be checked over the available network routes. |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Blocked | Measured on Ascend 910B3: `import torchao` (0.18.0 source pin) completes under the shim and the official smoke suite passes 3/3; quantize_llama_4.py additionally needs mslk and the gated meta-llama/Llama-4-Scout-17B-16E-Instruct weights, which this host does not have. |
