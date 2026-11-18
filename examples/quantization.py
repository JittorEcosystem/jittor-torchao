"""Quantise a linear layer with torchao and run one forward."""
import jittor as jt
from torchao.quantization import int8_weight_only, quantize_

model = jt.nn.Linear(64, 64)
quantize_(model, int8_weight_only())
print(tuple(model(jt.randn((2, 64))).shape))
