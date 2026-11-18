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
| Ascend | Unverified |

<a id="quantize-llama-4"></a>

## LLaMA quantisation with quantize_

Upstream example: [`examples/quantize_llama_4.py`](https://github.com/pytorch/ao/blob/917da9cd03b4f7c3653987b7cd73d1beeb1b5807/examples/quantize_llama_4.py)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Blocked | torchao v0.18.0 imports torch.sparse._triton_ops_meta and gates its C++ extensions on torch>=2.11; the pinned Jittor 2.0.2 compat reports torch 2.0.2, so the import fails before any test runs |
| NVIDIA / CUDA | Blocked | torchao v0.18.0 imports torch.sparse._triton_ops_meta and gates its C++ extensions on torch>=2.11; the pinned Jittor 2.0.2 compat reports torch 2.0.2, so the import fails before any test runs |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Blocked | torchao v0.18.0 imports torch.sparse._triton_ops_meta and gates its C++ extensions on torch>=2.11; the pinned Jittor 2.0.2 compat reports torch 2.0.2, so the import fails before any test runs |
