# 开发与维护

- 本仓不修改上游，也不复制上游示例：示例以路径 + 入口的形式登记，运行在上游 checkout 里。
- 改 pin 时同时改 `compatibility.json`、`jittor_torchao/pins.py` 与 `upstream/lock.json`，
  否则主机契约失败。
- 新增任务 = 在 `upstream/lock.json` 的 `examples` 里登记上游路径，在
  `support/tasks.json` 写标题，并在 `support/scope.json` 加同 id 的 case。
- 有真实运行后，更新对应 case 的设备状态，并在 `support/results.json` 记录证据。
- 发布前跑 `tools/run_host_tests.py` 与 `tools/check_package.py`。
