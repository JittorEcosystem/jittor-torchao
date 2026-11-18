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

- `smoke`: 2 collected, 2 passed, 0 failed, 0 skipped; hardware Ascend 910B3 (probe); commit `917da9cd03b4`
  not applicable: upstream.snapshot.test.test_lean_import.TestLeanImportNoDeviceQuery::test_torchao_import_does_not_query_cuda - the assertion requires that import never queries the GPU; Jittor must initialise its device at import, so the scenario does not apply

<a id="quantize-llama-4"></a>

## LLaMA quantisation with quantize_

Upstream example: [`examples/quantize_llama_4.py`](https://github.com/pytorch/ao/blob/917da9cd03b4f7c3653987b7cd73d1beeb1b5807/examples/quantize_llama_4.py)

| Device | Result | Uncovered |
| --- | --- | --- |
| CPU | Blocked | torchao now imports; the official lean-import suite is 2/3. The failing assertion requires that import never queries the GPU, while Jittor initializes its device during import; the quantisation examples still need Triton/C++ kernels |
| NVIDIA / CUDA | Blocked | torchao now imports; the official lean-import suite is 2/3. The failing assertion requires that import never queries the GPU, while Jittor initializes its device during import; the quantisation examples still need Triton/C++ kernels |
| AMD / ROCm | Not applicable | ROCm is out of scope for this repository |
| Ascend | Blocked | torchao now imports; the official lean-import suite is 2/3. The failing assertion requires that import never queries the GPU, while Jittor initializes its device during import; the quantisation examples still need Triton/C++ kernels |
