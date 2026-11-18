"""本仓最小接入示例：torchao 量化一个线性层并前向。

任务与验收范围见 support/tasks.json；本文件只是接入冒烟，未在设备上验证。
"""
import jittor as jt
from torchao.quantization import int8_weight_only, quantize_

model = jt.nn.Linear(64, 64)
quantize_(model, int8_weight_only())
print(tuple(model(jt.randn((2, 64))).shape))
