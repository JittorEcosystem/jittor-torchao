"""本仓最小接入示例：在 Jittor Torch shim 下运行 torchao v0.18.0 仿射量化原语。

任务与验收范围见 support/tasks.json；本文件只是接入冒烟，不是官方任务。
"""
import jittor as jt
import torch
from torchao.quantization.quant_primitives import (
    MappingType,
    choose_qparams_affine,
    dequantize_affine,
    quantize_affine,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
weight = torch.randn(16, 64, device=device, dtype=torch.float32)
scale, zero_point = choose_qparams_affine(
    weight, MappingType.SYMMETRIC, (1, 64), torch.int8
)
qweight = quantize_affine(weight, (1, 64), scale, zero_point, torch.int8)
dequant = dequantize_affine(qweight, (1, 64), scale, zero_point, torch.int8)
print(
    {
        "jittor_var": issubclass(torch.Tensor, jt.Var),
        "device": str(qweight.device),
        "qdtype": str(qweight.dtype),
        "shape": tuple(dequant.shape),
        "max_abs_err": round(float((weight - dequant).abs().max()), 6),
    }
)
