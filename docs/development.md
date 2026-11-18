# 开发

- 本仓不修改上游：上游包与 Jittor 的问题带证据上报，不在这里绕过。
- 改 pin 时同时改 `compatibility.json` 与 `jittor_torchao/pins.py`，否则主机契约失败。
- 每次真实运行都要更新 `support/tasks.json` 里对应任务的状态，并用
  `tools/support_matrix.py` 重新生成支持与验证页。
- 发布前跑 `tools/run_host_tests.py` 与 `tools/check_package.py`。
