# Jittor torchao

[English](README.en.md) · [使用文档](docs/index.md)

为固定版本的 **torchao** 提供 **Jittor + jittor-compat** 集成。安装并启用 Jittor 前端后，
在已注明的支持范围内继续使用官方 API；本仓维护集成边界与证据，不修改上游代码。

## 版本与状态

| 组件 | 配套版本 |
|---|---|
| torchao | v0.18.0 / `917da9cd` |
| Jittor core | 2.0.2 / `dd7540eca7a6` |
| jittor-compat | 2.0.2 / `dd7540eca7a6` |
| 本 adapter | 2.0.0.dev1 （开发版） |

已通过 **10 项 host 契约与工具测试**（pin 自洽、任务/范围模型、文档生成、打包检查）；
`support/tasks.json` 登记了 1 个**上游固定提交的官方示例**（路径见
[功能与芯片支持](docs/support.md)）。设备侧状态与证据以[功能与芯片支持](docs/support.md)与[验证记录](docs/validation.md)为准：
每条状态都绑定当前 pin 的执行记录，或写明阻塞原因；升级规则见[开发与维护](docs/development.md)。

## 开始使用

1. 按[安装与使用](docs/quickstart.md)建立独立 Jittor 环境并启用 compat。
2. 在上游固定提交 `917da9cd` 的 checkout 里运行官方示例；任务清单与链接见
   [功能与芯片支持](docs/support.md)。
3. 确认功能边界后，按[测速指南](docs/benchmarks.md)测量本库的常用任务。

## 文档

| 我要做什么 | 入口 |
|---|---|
| 安装并尝试运行 | [安装与使用](docs/quickstart.md) |
| 查询某功能、某芯片是否支持 | [功能与芯片支持](docs/support.md) |
| 查看选定配置与执行证据 | [验证记录](docs/validation.md) |
| 运行测试、查看当前验收 | [测试与验证](docs/testing.md) |
| 比较延迟与吞吐 | [测速](docs/benchmarks.md) |
| 升级适配或创建其他库的 adapter | [开发与维护](docs/development.md) |

## 仓库结构

```text
jittor_torchao/    torchao 专属适配代码与 pin
upstream/             固定版本的官方来源、示例清单、官方测试快照与选择
tests/                adapter 自身测试
examples/             本仓最小接入示例（任务指向上游官方示例）
support/              支持声明、任务表与当前证据
tools/                测试、支持页生成、打包检查
docs/                 面向使用者与维护者的文档
```

任务指向上游官方示例，本仓不复制示例代码；集成代码与测试留在本仓。
每个下游项目独立维护一个仓库；通用计算能力修回 Jittor，Torch 公共语义修回 compat。

[许可证](LICENSE.txt) · [官方 torchao](https://github.com/pytorch/ao)
