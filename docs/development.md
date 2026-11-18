# 开发与维护

- 本仓不修改上游：上游包与 Jittor 的问题带证据上报，不在这里绕过。
- 改 pin 时同时改 `compatibility.json`、`jittor_torchao/pins.py` 与 `upstream/lock.json`，
  否则主机契约失败。
- 有真实运行后，更新 `support/scope.json` 里对应 case 的设备状态，并在
  `support/results.json` 记录证据；`tools/support_matrix.py --check` 负责两边一致。
- 新增任务 = 在 `examples/` 加最小官方 API 示例，并在 `support/tasks.json` 登记标题。
- 发布前跑 `tools/run_host_tests.py` 与 `tools/check_package.py`。
