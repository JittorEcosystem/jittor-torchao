# Jittor torchao

[English](README.en.md) · [使用文档](docs/index.md)

为固定版本的 **torchao** 提供 **Jittor + jittor.compat** 集成：安装并启用 compat 后，
继续使用官方 API 与官方测试。本仓只维护 pin、主机契约与验证状态，不修改上游代码。

## 版本与状态

| 组件 | 固定版本 |
| --- | --- |
| 本包 | `2.0.0.dev1` |
| torchao | v0.18.0 / `917da9cd` |
| Jittor core | `2.0.2` / `0a23c241` |
| jittor-compat | `2.0.2` / `0a23c241` |

本 checkout **尚未在设备上验证**：验证页只记录 pin 与声明边界；任何"可用"的结论都需要
按[开发](docs/development.md)的规则补上真实运行证据。

## 三步开始

1. 按[快速开始](docs/quickstart.md)建立独立 Jittor 环境并启用 compat shim。
2. 在 pin 的上游提交上安装 torchao，照常使用官方 API。
3. 跑 `python tools/run_host_tests.py` 与 `python tools/check_package.py`。

## 文档

| 任务 | 文档 |
| --- | --- |
| 安装与首次运行 | [快速开始](docs/quickstart.md) |
| 上游测试怎么跑 | [上游指南](docs/upstream-guide.md) |
| 主机契约 | [测试](docs/testing.md) |
| 支持范围 | [支持范围](docs/support.md) |
| 验证状态 | [验证状态](docs/validation.md) |
| 维护本仓 | [开发](docs/development.md) |

## 仓库结构

```text
jittor_torchao/    pin 与版本口径
tests/       主机契约
tools/       宿主测试、支持页生成与打包检查
support/     任务顺序与支持声明
docs/        面向使用者与维护者的文档
```

每个下游项目独立维护一个仓库；通用计算能力修回 Jittor，Torch 公共语义修回 compat。

[许可证](LICENSE.txt)
