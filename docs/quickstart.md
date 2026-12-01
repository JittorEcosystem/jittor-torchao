# 安装与使用

1. 按 Jittor 的方式安装 `2.0.2`（`4f57a675661e99936cc8319957304e02eff41797`）并启用 `jittor.compat`（`JITTOR_TORCH_SHIM=1`）；
2. 在 `https://github.com/pytorch/ao` 按固定提交 `917da9cd03b4f7c3653987b7cd73d1beeb1b5807` 取上游 checkout；
3. 先用 `python examples/minimal.py` 确认接入；再在上游 checkout 内按示例自身文档
   运行官方示例（任务与入口见[功能与芯片支持](support.md)）；
4. 跑一次[上游测试](upstream-guide.md)并把环境、卡数与结果补到[验证记录](validation.md)。

原因：量化（int8/int4、affine quant）在 Ascend 上还是空白；torchao 是 PyTorch 侧的参考实现。

设备侧已记录结论与限制见[功能与芯片支持](support.md)和[验证记录](validation.md)，命令以上游文档为准。
