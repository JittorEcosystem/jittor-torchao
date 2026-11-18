# 上游指南

上游仓：https://github.com/pytorch/ao @ `917da9cd03b4f7c3653987b7cd73d1beeb1b5807`（v0.18.0）。

- 官方测试位于上游 checkout 内（`tests/` 或 `test/`），按上游 README 的方式运行；
- 本仓不内置上游快照：`upstream/lock.json` 固定来源，`support/upstream-suites.json`
  记录可执行的选择，理由见 `upstream/README.md`；
- 任何失败都在本仓的记录里标成上游问题，不在本仓绕过。
