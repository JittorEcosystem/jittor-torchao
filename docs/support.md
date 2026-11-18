# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

单测优先；其余按常用核心任务排序。状态是声明的支持边界，只有在绑定当前 pin 的真实执行记录之后才会变成已验证。

| 任务 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
| --- | --- | --- | --- | --- |
| [单测](testing.md) | 已验证 | 未验证 | 未验证 | 未验证 |
| [LLaMA 量化（quantize_）](https://github.com/pytorch/ao/blob/917da9cd03b4f7c3653987b7cd73d1beeb1b5807/examples/quantize_llama_4.py) | 未验证 | 未验证 | 不适用 | 未验证 |
