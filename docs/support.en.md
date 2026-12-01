# Feature and hardware support

[中文](support.md) · [English](support.en.md)

Upstream unit tests come first, followed by official tasks. Tasks with a passing record appear first, followed by partially verified tasks. Task names link to examples at the pinned upstream commit. Device statuses link to validation details.

This integration pins [torchao v0.18.0](https://github.com/pytorch/ao/tree/917da9cd03b4f7c3653987b7cd73d1beeb1b5807) and [Jittor 2.0.2](https://github.com/Jittor/jittor/tree/f0e8625527aa39b62280ba936ada1c791ac2158d).

[Validation](validation.en.md) · [Acceptance and reproduction](testing.en.md)

| Item | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
| --- | --- | --- | --- | --- |
| [Upstream unit tests](testing.en.md) | [Passed](validation.en.md#unit-tests)<br>4 selected test nodes | [Passed](validation.en.md#unit-tests)<br>9 selected test nodes | [Unverified](validation.en.md#unit-tests) | [Passed](validation.en.md#unit-tests)<br>3 selected test nodes |
| [LLaMA quantisation with quantize_](https://github.com/pytorch/ao/blob/917da9cd03b4f7c3653987b7cd73d1beeb1b5807/examples/quantize_llama_4.py) | [Blocked](validation.en.md#quantize-llama-4) | [Blocked](validation.en.md#quantize-llama-4) | [Not applicable](validation.en.md#quantize-llama-4) | [Blocked](validation.en.md#quantize-llama-4) |

Passed applies to the recorded scope. Partially verified indicates incomplete coverage. Blocked means validation could not finish under the current conditions. Unverified means no validation conclusion is recorded. Not applicable means the item is outside the validation scope for that device.
