# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

先列出上游单测，再列出官方任务。有通过记录的任务排在前面，其次是部分验证的任务。任务名链接到固定提交的上游示例，设备状态链接到验证记录。

当前集成固定使用 [torchao v0.18.0](https://github.com/pytorch/ao/tree/917da9cd03b4f7c3653987b7cd73d1beeb1b5807) 和 [Jittor 2.0.2](https://github.com/Jittor/jittor/tree/f0e8625527aa39b62280ba936ada1c791ac2158d)。

[验证记录](validation.md) · [验收与复现方法](testing.md)

| 项目 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
| --- | --- | --- | --- | --- |
| [上游单测](testing.md) | [通过](validation.md#unit-tests)<br>4 个选定测试节点 | [通过](validation.md#unit-tests)<br>9 个选定测试节点 | [未验证](validation.md#unit-tests) | [通过](validation.md#unit-tests)<br>3 个选定测试节点 |
| [LLaMA 量化（quantize_）](https://github.com/pytorch/ao/blob/917da9cd03b4f7c3653987b7cd73d1beeb1b5807/examples/quantize_llama_4.py) | [阻塞](validation.md#quantize-llama-4) | [阻塞](validation.md#quantize-llama-4) | [不适用](validation.md#quantize-llama-4) | [阻塞](validation.md#quantize-llama-4) |

通过指记录中的选定范围已通过。部分验证表示只覆盖了部分范围。阻塞表示当前条件下无法完成验收。未验证表示尚无验收结论。不适用表示该项不在此设备的验收范围内。
