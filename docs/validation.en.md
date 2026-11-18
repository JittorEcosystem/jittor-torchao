# Validation

[中文](validation.md) · [English](validation.en.md)

Rendered from the same scope and evidence as the support table; every task has a fixed section.

[支持范围](support.md) · [测试说明](testing.md)

<a id="unit-tests"></a>

## Unit tests

Recorded host: 7 passed, 0 skipped (`python tools/run_host_tests.py`). Pins, the task/scope model, the upstream example inventory and packaging only; no device acceptance.

| Device | Result |
| --- | --- |
| CPU | Verified |
| NVIDIA / CUDA | Unverified |
| AMD / ROCm | Unverified |
| Ascend | Unverified |

<a id="llama-quantize"></a>

## LLaMA quantisation with quantize_

Upstream example: [`examples/quantize_llama_4.py`](https://github.com/pytorch/ao/blob/917da9cd03b4f7c3653987b7cd73d1beeb1b5807/examples/quantize_llama_4.py)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Unverified | All configurations unverified |
| NVIDIA / CUDA | Unverified | All configurations unverified |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Unverified | All configurations unverified |
