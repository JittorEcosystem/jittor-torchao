"""本仓最小接入示例：在 Jittor Torch shim 下运行 torchao v0.18.0 仿射量化原语与 quantize_() 端到端工作流。

任务与验收范围见 support/tasks.json；本文件只是接入冒烟，不是官方任务。
"""
import copy
import io

import jittor as jt
from jittor._runtime.fallback import forbid_backend_fallbacks
import torch
import torch.nn as nn
from torchao.quantization import Int8WeightOnlyConfig, quantize_
from torchao.quantization.quant_primitives import (
    MappingType,
    choose_qparams_affine,
    dequantize_affine,
    quantize_affine,
)
from torchao.quantization.quantize_.workflows.int8.int8_tensor import Int8Tensor
from torchao.utils import get_model_size_in_bytes

device = "cuda" if torch.cuda.is_available() else "cpu"
fallback_before = jt.core.backend_fallback_count()

with forbid_backend_fallbacks():
    torch.manual_seed(42)
    weight = torch.randn(16, 64, device=device, dtype=torch.float32)
    scale, zero_point = choose_qparams_affine(
        weight, MappingType.SYMMETRIC, (1, 64), torch.int8
    )
    qweight = quantize_affine(weight, (1, 64), scale, zero_point, torch.int8)
    dequant = dequantize_affine(qweight, (1, 64), scale, zero_point, torch.int8)

    model = nn.Sequential(nn.Linear(64, 32, bias=True, device=device, dtype=torch.float32)).eval()
    x = torch.randn(4, 64, device=device, dtype=torch.float32)
    ref = model(x)
    size_before = get_model_size_in_bytes(model)
    qmodel = copy.deepcopy(model)
    quantize_(qmodel, Int8WeightOnlyConfig())
    out = qmodel(x)
    size_after = get_model_size_in_bytes(qmodel)
    qw = qmodel[0].weight

    buf = io.BytesIO()
    torch.save(qmodel.state_dict(), buf)
    buf.seek(0)
    sd = torch.load(buf, weights_only=True)
    reloaded = copy.deepcopy(model)
    reloaded.load_state_dict(sd, assign=True)
    out_reloaded = reloaded(x)
    checkpoint_err = float((out - out_reloaded).abs().max())

fallback_after = jt.core.backend_fallback_count()
print(
    {
        "jittor_var": issubclass(torch.Tensor, jt.Var),
        "torch_c_file": getattr(torch._C, "__file__", None),
        "device": str(qweight.device),
        "qdtype": str(qweight.dtype),
        "shape": tuple(dequant.shape),
        "primitive_max_abs_err": round(float((weight - dequant).abs().max()), 6),
        "quantize_weight_type": type(qw).__name__,
        "quantize_is_int8_and_param": isinstance(qw, Int8Tensor) and isinstance(qw, nn.Parameter),
        "quantize_max_abs_err": round(float((ref - out).abs().max()), 6),
        "checkpoint_assign_max_abs_err": round(checkpoint_err, 6),
        "compression_ratio": round(size_before / size_after, 3),
        "fallback": f"{fallback_before} -> {fallback_after}",
    }
)
