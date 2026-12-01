#!/usr/bin/env python3
"""Verify end-to-end torchao.quantize_() workflows and optional native PyTorch L2 parity.

Runs deterministic numpy-seeded models on CPU or CUDA so Jittor + jittor-compat + torchao
can be compared directly against an isolated native PyTorch + torchao oracle process.
"""

import argparse
import contextlib
import copy
import io
import json
import pathlib
import pickle
import sys

import numpy as np
import torch
import torch.nn as nn
from torchao.quantization import (
    Float8DynamicActivationFloat8WeightConfig,
    Int4WeightOnlyConfig,
    Int8DynamicActivationInt8WeightConfig,
    Int8WeightOnlyConfig,
    IntxWeightOnlyConfig,
    quantize_,
)
from torchao.quantization.granularity import PerGroup
from torchao.quantization.quantize_.workflows import Int4PackingFormat
from torchao.quantization.quantize_.workflows.int8.int8_tensor import Int8Tensor
from torchao.quantization.quantize_.workflows.intx.intx_unpacked_to_int8_tensor import (
    IntxUnpackedToInt8Tensor,
)
from torchao.quantization.utils import compute_error
from torchao.testing.model_architectures import ToyTwoLinearModel, TransformerBlock
from torchao.utils import get_model_size_in_bytes


def _np_tensor(rng, shape, device, dtype=torch.float32, scale=0.25):
    arr = (rng.standard_normal(shape) * scale).astype(np.float32)
    return torch.tensor(arr, dtype=dtype, device=device)


def _to_numpy_f32(t):
    return t.detach().to(torch.float32).cpu().numpy()


def _init_module_deterministically(module, seed, device, dtype=torch.float32):
    rng = np.random.default_rng(seed)
    with torch.no_grad():
        for name, param in module.named_parameters():
            shape = tuple(param.shape)
            if "norm" in name and param.ndim == 1:
                arr = np.ones(shape, dtype=np.float32)
            elif name.endswith("bias"):
                arr = (rng.standard_normal(shape) * 0.05).astype(np.float32)
            else:
                arr = (rng.standard_normal(shape) * 0.2).astype(np.float32)
            param.copy_(torch.tensor(arr, dtype=dtype, device=device))
    return module


def _make_mlp(device, dtype=torch.float32, seed=101):
    model = ToyTwoLinearModel(64, 128, 64, dtype=dtype, device=device, has_bias=True).eval()
    return _init_module_deterministically(model, seed, device, dtype)


def _make_transformer(device, dtype=torch.float32, seed=202):
    model = TransformerBlock(64, num_heads=4, mlp_ratio=4, dtype=dtype).to(device).eval()
    return _init_module_deterministically(model, seed, device, dtype)


def _make_linear_seq(device, dtype=torch.float32, seed=303):
    model = nn.Sequential(nn.Linear(64, 32, bias=True, dtype=dtype, device=device)).eval()
    return _init_module_deterministically(model, seed, device, dtype)


def _make_embedding_seq(device, dtype=torch.float32, seed=404):
    model = nn.Sequential(nn.Embedding(128, 64, dtype=dtype, device=device)).eval()
    return _init_module_deterministically(model, seed, device, dtype)


def _run_model_workflow(name, model, x, config, expected_cls, filter_fn=None, save_arrays=None):
    size_before = get_model_size_in_bytes(model)
    with torch.no_grad():
        ref = model(x)
    qmodel = copy.deepcopy(model)
    if filter_fn is None:
        quantize_(qmodel, config)
    else:
        quantize_(qmodel, config, filter_fn=filter_fn)
    with torch.no_grad():
        out = qmodel(x)
    size_after = get_model_size_in_bytes(qmodel)

    first_qweight = None
    for _, param in qmodel.named_parameters():
        if isinstance(param, expected_cls):
            first_qweight = param
            break
    if first_qweight is None:
        raise AssertionError(f"{name}: no parameter of type {expected_cls.__name__} found")
    if not isinstance(first_qweight, nn.Parameter):
        raise AssertionError(f"{name}: quantized weight is not nn.Parameter")

    out_f32 = out.to(torch.float32)
    ref_f32 = ref.to(torch.float32)
    max_abs_err = float((ref_f32 - out_f32).abs().max())
    sqnr = float(compute_error(ref_f32, out_f32))
    if not np.isfinite(max_abs_err):
        raise AssertionError(f"{name}: non-finite output error {max_abs_err}")

    if save_arrays is not None:
        save_arrays[f"{name}__out"] = _to_numpy_f32(out)
        save_arrays[f"{name}__ref"] = _to_numpy_f32(ref)
        if hasattr(first_qweight, "qdata"):
            save_arrays[f"{name}__qdata"] = first_qweight.qdata.detach().cpu().numpy()
        if hasattr(first_qweight, "scale"):
            save_arrays[f"{name}__scale"] = _to_numpy_f32(first_qweight.scale)

    return {
        "status": "pass",
        "weight_type": type(first_qweight).__name__,
        "is_param": isinstance(first_qweight, nn.Parameter),
        "device": str(out.device),
        "dtype": str(out.dtype),
        "shape": list(out.shape),
        "max_abs_err_vs_fp": round(max_abs_err, 6),
        "sqnr_db": round(sqnr, 2),
        "size_before_bytes": int(size_before),
        "size_after_bytes": int(size_after),
        "compression_ratio": round(size_before / size_after, 3),
    }


def _run_lifecycle_checks(device):
    rng = np.random.default_rng(505)
    m = nn.Linear(64, 32, bias=True, dtype=torch.float32, device=device).eval()
    _init_module_deterministically(m, 505, device, torch.float32)
    x = _np_tensor(rng, (4, 64), device, torch.float32)

    quantize_(m, Int8WeightOnlyConfig())
    with torch.no_grad():
        out0 = m(x)

    assert isinstance(m.weight, Int8Tensor) and isinstance(m.weight, nn.Parameter)

    # Slicing
    sliced = m.weight[:16]
    assert tuple(sliced.shape) == (16, 64), f"bad slice shape {sliced.shape}"
    assert torch.equal(sliced.qdata, m.weight.qdata[:16])
    assert torch.equal(sliced.scale, m.weight.scale[:16])

    # clone / contiguous / dequantize
    cloned = m.weight.clone()
    assert isinstance(cloned, Int8Tensor)
    assert torch.equal(cloned.qdata, m.weight.qdata)
    contig = m.weight.contiguous()
    assert isinstance(contig, Int8Tensor)
    deq = m.weight.dequantize()
    assert tuple(deq.shape) == (32, 64)

    # copy_
    m2 = nn.Linear(64, 32, bias=True, dtype=torch.float32, device=device).eval()
    _init_module_deterministically(m2, 606, device, torch.float32)
    quantize_(m2, Int8WeightOnlyConfig())
    m2.weight.copy_(m.weight)
    assert torch.equal(m2.weight.qdata, m.weight.qdata)
    assert torch.equal(m2.weight.scale, m.weight.scale)

    # copy.deepcopy
    m3 = copy.deepcopy(m)
    assert isinstance(m3.weight, Int8Tensor) and isinstance(m3.weight, nn.Parameter)
    with torch.no_grad():
        out3 = m3(x)
    deepcopy_err = float((out0 - out3).abs().max())
    assert deepcopy_err <= 1e-6, f"deepcopy mismatch {deepcopy_err}"

    # state_dict + pickle round-trip
    sd = m.state_dict()
    buf = io.BytesIO()
    pickle.dump(sd, buf)
    del sd
    buf.seek(0)
    sd_loaded = pickle.load(buf)
    assert isinstance(sd_loaded["weight"], Int8Tensor)
    assert torch.equal(sd_loaded["weight"].qdata, m.weight.qdata)
    m4 = nn.Linear(64, 32, bias=True, dtype=torch.float32, device=device).eval()
    m4.weight = nn.Parameter(sd_loaded["weight"], requires_grad=False)
    m4.bias = nn.Parameter(sd_loaded["bias"], requires_grad=False)
    with torch.no_grad():
        out4 = m4(x)
    pickle_sd_err = float((out0 - out4).abs().max())
    assert pickle_sd_err <= 1e-6, f"pickle state_dict mismatch {pickle_sd_err}"

    # Cross-device round-trip on CUDA
    slice_shape = list(sliced.shape)
    dequant_shape = list(deq.shape)
    del sliced, cloned, contig, deq
    cross_device = "n/a"
    if device == "cuda":
        m.cpu()
        assert isinstance(m.weight, Int8Tensor) and isinstance(m.weight, nn.Parameter)
        assert str(m.weight.qdata.device) == "cpu"
        with torch.no_grad():
            out_cpu = m(x.cpu())
        m.to("cuda")
        assert isinstance(m.weight, Int8Tensor) and isinstance(m.weight, nn.Parameter)
        assert str(m.weight.qdata.device).startswith("cuda")
        with torch.no_grad():
            out_back = m(x)
        cpu_vs_cuda = float((out0.cpu() - out_cpu).abs().max())
        back_vs_orig = float((out0 - out_back).abs().max())
        assert cpu_vs_cuda <= 1e-5, f"cpu vs cuda err {cpu_vs_cuda}"
        assert back_vs_orig <= 1e-6, f"cuda round-trip err {back_vs_orig}"
        cross_device = {
            "cpu_vs_cuda_max_abs_err": round(cpu_vs_cuda, 7),
            "cuda_roundtrip_max_abs_err": round(back_vs_orig, 7),
        }

    return {
        "status": "pass",
        "slice_shape": slice_shape,
        "dequant_shape": dequant_shape,
        "clone_ok": True,
        "contiguous_ok": True,
        "copy_ok": True,
        "deepcopy_max_abs_err": round(deepcopy_err, 7),
        "pickle_state_dict_max_abs_err": round(pickle_sd_err, 7),
        "cross_device": cross_device,
    }


def _probe_blockers(device):
    probes = {}

    # 1. Int4WeightOnlyConfig default (PLAIN) & TILE_PACKED_TO_4D
    for label, fmt in (
        ("int4_wo_plain", Int4PackingFormat.PLAIN),
        ("int4_wo_tile_packed_to_4d", Int4PackingFormat.TILE_PACKED_TO_4D),
    ):
        try:
            m = nn.Linear(128, 64, bias=False, dtype=torch.bfloat16, device=device).eval()
            quantize_(m, Int4WeightOnlyConfig(group_size=32, int4_packing_format=fmt))
            _ = m(torch.randn(4, 128, dtype=torch.bfloat16, device=device))
            probes[label] = {"status": "pass"}
        except Exception as exc:
            probes[label] = {"status": "blocked", "error": f"{type(exc).__name__}: {exc}"}

    # 2. Float8DynamicActivationFloat8WeightConfig
    try:
        m = nn.Linear(128, 64, bias=False, dtype=torch.bfloat16, device=device).eval()
        quantize_(m, Float8DynamicActivationFloat8WeightConfig())
        _ = m(torch.randn(4, 128, dtype=torch.bfloat16, device=device))
        probes["float8_dynamic_a8w8"] = {"status": "pass"}
    except Exception as exc:
        probes["float8_dynamic_a8w8"] = {"status": "blocked", "error": f"{type(exc).__name__}: {exc}"}

    # 3. load_state_dict(..., assign=True) with pickled Int8Tensor state_dict
    try:
        m = nn.Linear(64, 32, bias=True, dtype=torch.float32, device=device).eval()
        quantize_(m, Int8WeightOnlyConfig())
        buf = io.BytesIO()
        pickle.dump(m.state_dict(), buf)
        buf.seek(0)
        sd = pickle.load(buf)
        m2 = nn.Linear(64, 32, bias=True, dtype=torch.float32, device=device).eval()
        m2.load_state_dict(sd, assign=True)
        _ = m2(torch.randn(4, 64, dtype=torch.float32, device=device))
        probes["load_state_dict_assign_int8"] = {"status": "pass"}
    except Exception as exc:
        probes["load_state_dict_assign_int8"] = {"status": "blocked", "error": f"{type(exc).__name__}: {exc}"}

    # 4. torchao.optim.AdamW8bit
    try:
        from torchao.optim import AdamW8bit

        m = nn.Linear(64, 64, dtype=torch.float32, device=device)
        opt = AdamW8bit(m.parameters(), lr=1e-3)
        loss = m(torch.randn(4, 64, dtype=torch.float32, device=device)).sum()
        loss.backward()
        opt.step()
        probes["adamw_8bit"] = {"status": "pass"}
    except Exception as exc:
        probes["adamw_8bit"] = {"status": "blocked", "error": f"{type(exc).__name__}: {exc}"}

    return probes


def _compare_npz(candidate_arrays, oracle_npz_path):
    oracle = np.load(oracle_npz_path)
    parity = {}
    workflow_names = sorted({k.split("__", 1)[0] for k in candidate_arrays if k.endswith("__out")})
    for name in workflow_names:
        c_out = candidate_arrays[f"{name}__out"]
        o_out = oracle[f"{name}__out"]
        diff = np.abs(c_out - o_out)
        entry = {
            "out_max_abs_err": round(float(diff.max()), 7),
            "out_mean_abs_err": round(float(diff.mean()), 7),
        }
        if f"{name}__qdata" in candidate_arrays and f"{name}__qdata" in oracle:
            cq = candidate_arrays[f"{name}__qdata"]
            oq = oracle[f"{name}__qdata"]
            entry["qdata_exact_match"] = bool(np.array_equal(cq, oq))
            entry["qdata_max_abs_diff"] = int(np.abs(cq.astype(np.int32) - oq.astype(np.int32)).max())
        if f"{name}__scale" in candidate_arrays and f"{name}__scale" in oracle:
            cs = candidate_arrays[f"{name}__scale"]
            os_ = oracle[f"{name}__scale"]
            entry["scale_max_abs_err"] = round(float(np.abs(cs - os_).max()), 8)
        parity[name] = entry
    return parity


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--oracle-mode", action="store_true",
                        help="Run under native PyTorch (skips Jittor shim assertions)")
    parser.add_argument("--probe-blockers", action="store_true",
                        help="Also record exact statuses of known blocked workflows")
    parser.add_argument("--save-npz", type=pathlib.Path,
                        help="Optional path to save output/qdata/scale arrays for L2 comparison")
    parser.add_argument("--compare-npz", type=pathlib.Path,
                        help="Optional oracle .npz path for L2 numerical parity comparison")
    parser.add_argument("--out", type=pathlib.Path,
                        help="Optional JSON report path")
    args = parser.parse_args(argv)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is False")

    runtime_info = {"device": args.device, "mode": "oracle" if args.oracle_mode else "jittor"}
    scope_cm = contextlib.nullcontext()
    fallback_before = None
    jt = None

    if not args.oracle_mode:
        import jittor as jt_mod
        from jittor._runtime.fallback import forbid_backend_fallbacks

        jt = jt_mod
        assert issubclass(torch.Tensor, jt.Var), "torch.Tensor must subclass jt.Var"
        assert getattr(torch._C, "__file__", None) is None, "native torch._C must not be loaded"
        fallback_before = int(jt.core.backend_fallback_count())
        scope_cm = forbid_backend_fallbacks()
        runtime_info.update(
            {
                "issubclass_jt_var": issubclass(torch.Tensor, jt.Var),
                "torch_c_file": getattr(torch._C, "__file__", None),
                "jt_use_cuda": int(jt.flags.use_cuda),
                "hardware": torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu",
            }
        )
    else:
        runtime_info.update(
            {
                "torch_version": torch.__version__,
                "hardware": torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu",
            }
        )

    arrays = {}
    rng = np.random.default_rng(777)
    x_2d_f32 = _np_tensor(rng, (8, 64), args.device, torch.float32)
    x_2d_bf16 = _np_tensor(rng, (8, 64), args.device, torch.bfloat16)
    x_3d_f32 = _np_tensor(rng, (2, 8, 64), args.device, torch.float32)
    idx_emb = torch.tensor(rng.integers(0, 128, size=(4, 8), dtype=np.int64), device=args.device)

    workflows = {}
    with scope_cm:
        workflows["int8_wo_perrow_linear"] = _run_model_workflow(
            "int8_wo_perrow_linear",
            _make_linear_seq(args.device, torch.float32),
            x_2d_f32,
            Int8WeightOnlyConfig(),
            Int8Tensor,
            save_arrays=arrays,
        )
        workflows["int8_wo_perrow_mlp"] = _run_model_workflow(
            "int8_wo_perrow_mlp",
            _make_mlp(args.device, torch.float32),
            x_2d_f32,
            Int8WeightOnlyConfig(),
            Int8Tensor,
            save_arrays=arrays,
        )
        workflows["int8_wo_perrow_transformer"] = _run_model_workflow(
            "int8_wo_perrow_transformer",
            _make_transformer(args.device, torch.float32),
            x_3d_f32,
            Int8WeightOnlyConfig(),
            Int8Tensor,
            save_arrays=arrays,
        )
        workflows["int8_wo_pergroup32_mlp"] = _run_model_workflow(
            "int8_wo_pergroup32_mlp",
            _make_mlp(args.device, torch.float32),
            x_2d_f32,
            Int8WeightOnlyConfig(granularity=PerGroup(32)),
            Int8Tensor,
            save_arrays=arrays,
        )
        workflows["int8_a8w8_dynamic_mlp"] = _run_model_workflow(
            "int8_a8w8_dynamic_mlp",
            _make_mlp(args.device, torch.float32),
            x_2d_f32,
            Int8DynamicActivationInt8WeightConfig(),
            Int8Tensor,
            save_arrays=arrays,
        )
        workflows["intx_int4_pergroup32_mlp"] = _run_model_workflow(
            "intx_int4_pergroup32_mlp",
            _make_mlp(args.device, torch.float32),
            x_2d_f32,
            IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(32)),
            IntxUnpackedToInt8Tensor,
            save_arrays=arrays,
        )
        workflows["int8_wo_embedding"] = _run_model_workflow(
            "int8_wo_embedding",
            _make_embedding_seq(args.device, torch.float32),
            idx_emb,
            Int8WeightOnlyConfig(),
            Int8Tensor,
            filter_fn=lambda m, _: isinstance(m, nn.Embedding),
            save_arrays=arrays,
        )
        workflows["int8_wo_bf16_mlp"] = _run_model_workflow(
            "int8_wo_bf16_mlp",
            _make_mlp(args.device, torch.bfloat16),
            x_2d_bf16,
            Int8WeightOnlyConfig(),
            Int8Tensor,
            save_arrays=arrays,
        )
        workflows["tensor_ops_lifecycle"] = _run_lifecycle_checks(args.device)

    if jt is not None:
        fallback_after = int(jt.core.backend_fallback_count())
        assert fallback_after == fallback_before == 0, (
            f"unexpected backend fallback: {fallback_before} -> {fallback_after}"
        )
        runtime_info["fallback_before"] = fallback_before
        runtime_info["fallback_after"] = fallback_after

    report = {"runtime": runtime_info, "workflows": workflows}
    if args.probe_blockers:
        report["blocker_probes"] = _probe_blockers(args.device)
    if args.save_npz:
        args.save_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.save_npz, **arrays)
    if args.compare_npz:
        report["l2_oracle_parity"] = _compare_npz(arrays, args.compare_npz)

    text = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
