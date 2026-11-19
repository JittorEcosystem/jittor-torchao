# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

单测在前，上游示例按任务顺序列出。点击设备状态查看验证范围、运行记录或阻塞原因。

[验证记录](validation.md) · [验收与复现方法](testing.md)

| 任务 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
| --- | --- | --- | --- | --- |
| [单测](testing.md) | [未验证](validation.md#unit-tests) | [未验证](validation.md#unit-tests) | [未验证](validation.md#unit-tests) | [已验证](validation.md#unit-tests)<br>3 个选定测试节点 |
| [LLaMA 量化（quantize_）](https://github.com/pytorch/ao/blob/917da9cd03b4f7c3653987b7cd73d1beeb1b5807/examples/quantize_llama_4.py) | [阻塞](validation.md#quantize-llama-4) | [阻塞](validation.md#quantize-llama-4) | [不适用](validation.md#quantize-llama-4) | [阻塞](validation.md#quantize-llama-4) |
