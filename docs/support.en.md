# Feature and hardware support

[中文](support.md) · [English](support.en.md)

Unit tests come first, followed by upstream examples. Select a device status to see the scope, run evidence or reason for a blocker.

[Validation](validation.en.md) · [Acceptance and reproduction](testing.en.md)

| Task | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
| --- | --- | --- | --- | --- |
| [Unit tests](testing.en.md) | [Unverified](validation.en.md#unit-tests) | [Unverified](validation.en.md#unit-tests) | [Unverified](validation.en.md#unit-tests) | [Verified](validation.en.md#unit-tests)<br>3 selected test nodes |
| [LLaMA quantisation with quantize_](https://github.com/pytorch/ao/blob/917da9cd03b4f7c3653987b7cd73d1beeb1b5807/examples/quantize_llama_4.py) | [Blocked](validation.en.md#quantize-llama-4) | [Blocked](validation.en.md#quantize-llama-4) | [Not applicable](validation.en.md#quantize-llama-4) | [Blocked](validation.en.md#quantize-llama-4) |
