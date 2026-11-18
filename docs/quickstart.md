# 安装与使用

1. 按 Jittor 的方式安装 `2.0.2`（`0a23c2410cf3571e15200466b4caf4019f90d8cf`）并启用 `jittor.compat`（`JITTOR_TORCH_SHIM=1`）；
2. 安装上游 `torchao` 到这个提交：`https://github.com/pytorch/ao` @ `917da9cd03b4f7c3653987b7cd73d1beeb1b5807`；
3. 用官方 API 原样使用，先跑 `examples/` 里的最小示例；
4. 跑一次[上游测试](upstream-guide.md)并把环境、卡数与结果补到[验证记录](validation.md)。

原因：量化（int8/int4、affine quant）在 Ascend 上还是空白；torchao 是 PyTorch 侧的参考实现。

本 checkout 尚未做过设备验证，命令以上游文档为准。
