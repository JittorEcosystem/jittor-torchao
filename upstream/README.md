# 上游来源

- 上游仓：https://github.com/pytorch/ao
- 固定版本：v0.18.0
- 固定提交：`917da9cd03b4f7c3653987b7cd73d1beeb1b5807`

本仓**不内置上游快照，也不复制示例代码**：官方源码、示例、测试与权重都从上游按上述
提交获取。`upstream/lock.json` 是机器可读的声明，并记录每个官方示例的路径、类型与
入口；`support/tasks.json` 是它的任务视图。`support/upstream-suites.json` 记录选定的
可执行测试（当前为空，尚未登记运行）。来源校验由 `tools/upstream_inventory.py` 与
主机契约检查。
