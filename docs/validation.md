# 验证记录

[中文](validation.md) · [English](validation.en.md)

与支持表由同一份范围和证据生成，每项任务有固定章节。

[支持范围](support.md) · [测试说明](testing.md)

<a id="unit-tests"></a>

## 单测

已记录 host：10 项通过、0 项跳过（`python tools/run_host_tests.py`）。仅 pin、任务/范围模型、上游快照与打包契约，不是设备验收。

| 设备 | 结果 |
| --- | --- |
| CPU | 未验证 |
| NVIDIA / CUDA | 未验证 |
| AMD / ROCm | 未验证 |
| Ascend | 已验证 |

**官方套件 / Ascend**

- `smoke`：采集 3、通过 3、失败 0、跳过 0；硬件 Ascend 910B3 (probe)；commit `917da9cd03b4`

<a id="quantize-llama-4"></a>

## LLaMA 量化（quantize_）

上游示例: [`examples/quantize_llama_4.py`](https://github.com/pytorch/ao/blob/917da9cd03b4f7c3653987b7cd73d1beeb1b5807/examples/quantize_llama_4.py)

| 设备 | 结果 | 未覆盖范围 |
| --- | --- | --- |
| CPU | 阻塞 | 官方 lean-import 套件已在 Ascend 上 3/3 通过；量化示例仍需要 Triton/C++ kernel |
| NVIDIA / CUDA | 阻塞 | 锁定框架在 RTX 4090 上成功导入 TorchAO。随后在隔离环境安装官方 mslk 1.4.0+cu132，同卡的原生 PyTorch 通过原版示例的 --help 和 FP8 按行量化检查。集成提交 10ba0dd8 在加载 mslk.so 时因缺少 libtorch C++ 扩展 ABI 停止。作业 195058。完整量化仍受 Llama-4-Scout 权重访问限制。 |
| AMD / ROCm | 不适用 | ROCm 不在本仓范围内 |
| Ascend | 阻塞 | Ascend 910B3 实测：`import torchao`（0.18.0 源码 pin）在本 shim 下可完成，官方 smoke 套件 3/3 通过；quantize_llama_4.py 还需要 mslk 与 gated 的 meta-llama/Llama-4-Scout-17B-16E-Instruct 权重，本机不具备。 |
