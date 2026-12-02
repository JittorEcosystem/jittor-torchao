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
from torchao.quantization.quantize_.workflows.int4.int4_tile_packed_to_4d_tensor import (
    Int4TilePackedTo4dTensor,
)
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


def _make_int4_linear_seq(device, dtype=torch.bfloat16, seed=808):
    model = nn.Sequential(nn.Linear(1024, 512, bias=True, dtype=dtype, device=device)).eval()
    return _init_module_deterministically(model, seed, device, dtype)


def _make_int4_mlp(device, dtype=torch.bfloat16, seed=909):
    model = ToyTwoLinearModel(1024, 1024, 1024, dtype=dtype, device=device, has_bias=True).eval()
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
        if hasattr(first_qweight, "scale_and_zero"):
            save_arrays[f"{name}__scale_and_zero"] = _to_numpy_f32(first_qweight.scale_and_zero)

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


def _verify_checkpoint_roundtrip(label, make_model, x, config, expected_cls, device):
    model = make_model()
    quantize_(model, config)
    assert isinstance(model.weight, expected_cls) and isinstance(model.weight, nn.Parameter), (
        f"{label}: expected {expected_cls.__name__} nn.Parameter after quantize_"
    )
    with torch.no_grad():
        out_orig = model(x)

    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)

    # Default torch.load(weights_only=True)
    buf.seek(0)
    sd = torch.load(buf, weights_only=True)
    assert isinstance(sd["weight"], expected_cls), (
        f"{label}: torch.load(weights_only=True) got {type(sd['weight']).__name__}"
    )
    assert tuple(sd["weight"].shape) == tuple(model.weight.shape)

    # map_location="cpu"
    buf.seek(0)
    sd_cpu = torch.load(buf, map_location="cpu", weights_only=True)
    assert isinstance(sd_cpu["weight"], expected_cls)
    assert sd_cpu["weight"].device.type == "cpu"
    assert sd_cpu["weight"].qdata.device.type == "cpu"

    # map_location="cuda" (on CUDA)
    map_location_cuda_ok = "n/a"
    if device == "cuda":
        buf.seek(0)
        sd_cuda = torch.load(buf, map_location="cuda", weights_only=True)
        assert isinstance(sd_cuda["weight"], expected_cls)
        assert sd_cuda["weight"].device.type == "cuda"
        assert sd_cuda["weight"].qdata.device.type == "cuda"
        map_location_cuda_ok = True

    # load_state_dict(sd, assign=True) onto unquantized module
    m_assign = make_model()
    res_assign = m_assign.load_state_dict(sd, assign=True)
    assert res_assign.missing_keys == [] and res_assign.unexpected_keys == []
    assert isinstance(m_assign.weight, expected_cls) and isinstance(m_assign.weight, nn.Parameter)
    with torch.no_grad():
        out_assign = m_assign(x)
    assign_true_err = float((out_orig.float() - out_assign.float()).abs().max())
    assert assign_true_err == 0.0, f"{label}: load_state_dict(assign=True) err {assign_true_err}"

    # load_state_dict(sd, assign=False) onto pre-quantized module
    m_copy = make_model()
    quantize_(m_copy, config)
    res_copy = m_copy.load_state_dict(sd, assign=False)
    assert res_copy.missing_keys == [] and res_copy.unexpected_keys == []
    assert isinstance(m_copy.weight, expected_cls) and isinstance(m_copy.weight, nn.Parameter)
    with torch.no_grad():
        out_copy = m_copy(x)
    assign_false_err = float((out_orig.float() - out_copy.float()).abs().max())
    assert assign_false_err == 0.0, f"{label}: load_state_dict(assign=False) err {assign_false_err}"

    return {
        "status": "pass",
        "loaded_type": type(sd["weight"]).__name__,
        "loaded_is_param": isinstance(sd["weight"], nn.Parameter),
        "weights_only_true_ok": True,
        "map_location_cpu_ok": True,
        "map_location_cuda_ok": map_location_cuda_ok,
        "assign_true_max_abs_err": round(assign_true_err, 7),
        "assign_false_max_abs_err": round(assign_false_err, 7),
    }


def _run_checkpoint_checks(device):
    rng = np.random.default_rng(612)
    x_f32 = _np_tensor(rng, (4, 64), device, torch.float32)

    def _make_f32_linear(seed):
        m = nn.Linear(64, 32, bias=True, dtype=torch.float32, device=device).eval()
        return _init_module_deterministically(m, seed, device, torch.float32)

    results = {
        "int8_tensor": _verify_checkpoint_roundtrip(
            "int8_tensor",
            lambda: _make_f32_linear(613),
            x_f32,
            Int8WeightOnlyConfig(),
            Int8Tensor,
            device,
        ),
        "intx_unpacked_to_int8_tensor": _verify_checkpoint_roundtrip(
            "intx_unpacked_to_int8_tensor",
            lambda: _make_f32_linear(614),
            x_f32,
            IntxWeightOnlyConfig(weight_dtype=torch.int4, granularity=PerGroup(32)),
            IntxUnpackedToInt8Tensor,
            device,
        ),
    }

    if device == "cuda":
        x_bf16 = _np_tensor(rng, (4, 1024), device, torch.bfloat16)

        def _make_bf16_linear():
            m = nn.Linear(1024, 512, bias=True, dtype=torch.bfloat16, device=device).eval()
            return _init_module_deterministically(m, 615, device, torch.bfloat16)

        int4_res = _verify_checkpoint_roundtrip(
            "int4_tile_packed_to_4d_tensor",
            _make_bf16_linear,
            x_bf16,
            Int4WeightOnlyConfig(group_size=32, int4_packing_format=Int4PackingFormat.TILE_PACKED_TO_4D),
            Int4TilePackedTo4dTensor,
            device,
        )
        # Also check slicing along dim=0 and dim=1 on Int4TilePackedTo4dTensor
        m_slice = _make_bf16_linear()
        quantize_(
            m_slice,
            Int4WeightOnlyConfig(group_size=32, int4_packing_format=Int4PackingFormat.TILE_PACKED_TO_4D),
        )
        s0 = m_slice.weight[:256]
        s1 = m_slice.weight[:, :512]
        assert isinstance(s0, Int4TilePackedTo4dTensor) and tuple(s0.shape) == (256, 1024)
        assert isinstance(s1, Int4TilePackedTo4dTensor) and tuple(s1.shape) == (512, 512)
        int4_res["slice_dim0_shape"] = list(s0.shape)
        int4_res["slice_dim1_shape"] = list(s1.shape)
        results["int4_tile_packed_to_4d_tensor"] = int4_res

    return results


def _run_cpu_int4pack_op_check(save_arrays=None):
    rng = np.random.default_rng(789)
    n, k, gs = 16, 64, 32
    w_int = torch.tensor(rng.integers(0, 16, size=(n, k), dtype=np.int32))
    x = torch.tensor((rng.standard_normal((3, k)) * 0.25).astype(np.float32), dtype=torch.bfloat16)
    scales = torch.tensor(rng.uniform(0.01, 0.11, size=(n, k // gs)).astype(np.float32), dtype=torch.bfloat16)
    zeros = torch.tensor((rng.standard_normal((n, k // gs)) * 0.05).astype(np.float32), dtype=torch.bfloat16)
    sz = torch.cat([scales.unsqueeze(-1), zeros.unsqueeze(-1)], dim=-1).transpose(-3, -2).contiguous()

    packed = torch.ops.aten._convert_weight_to_int4pack_for_cpu(w_int, 8)
    out = torch.ops.aten._weight_int4pack_mm_for_cpu(x, packed, gs, sz)
    w_deq = (
        (w_int.float().reshape(n, k // gs, gs) - 8.0) * scales.float().unsqueeze(-1)
        + zeros.float().unsqueeze(-1)
    ).reshape(n, k)
    ref = torch.matmul(x.float(), w_deq.t())
    max_abs_err = float((out.float() - ref).abs().max())
    assert max_abs_err <= 0.05, f"cpu int4pack_for_cpu err vs deq ref too high: {max_abs_err}"

    if save_arrays is not None:
        save_arrays["cpu_int4pack_mm__out"] = _to_numpy_f32(out)
        save_arrays["cpu_int4pack_mm__ref"] = _to_numpy_f32(ref)

    return {
        "status": "pass",
        "packed_shape": list(packed.shape),
        "packed_dtype": str(packed.dtype),
        "out_shape": list(out.shape),
        "out_dtype": str(out.dtype),
        "max_abs_err_vs_f32_ref": round(max_abs_err, 6),
    }


def _probe_blockers(device):
    probes = {}

    # 1. Int4WeightOnlyConfig default (PLAIN) - requires mslk
    try:
        m = nn.Linear(128, 64, bias=False, dtype=torch.bfloat16, device=device).eval()
        quantize_(m, Int4WeightOnlyConfig(group_size=32, int4_packing_format=Int4PackingFormat.PLAIN))
        _ = m(torch.randn(4, 128, dtype=torch.bfloat16, device=device))
        probes["int4_wo_plain"] = {"status": "pass"}
    except Exception as exc:
        probes["int4_wo_plain"] = {"status": "blocked", "error": f"{type(exc).__name__}: {exc}"}

    # 2. Float8DynamicActivationFloat8WeightConfig
    try:
        m = nn.Linear(128, 64, bias=False, dtype=torch.bfloat16, device=device).eval()
        quantize_(m, Float8DynamicActivationFloat8WeightConfig())
        _ = m(torch.randn(4, 128, dtype=torch.bfloat16, device=device))
        probes["float8_dynamic_a8w8"] = {"status": "pass"}
    except Exception as exc:
        probes["float8_dynamic_a8w8"] = {"status": "blocked", "error": f"{type(exc).__name__}: {exc}"}

    # 3. torchao.optim.AdamW8bit / AdamW4bit (init + add_param_group unblocked; step reaches torch.compile(fullgraph=True))
    from torchao.optim import AdamW4bit, AdamW8bit

    for label, opt_cls in (("adamw_8bit", AdamW8bit), ("adamw_4bit", AdamW4bit)):
        init_ok = False
        try:
            m1 = nn.Linear(64, 64, dtype=torch.float32, device=device)
            m2 = nn.Linear(64, 64, dtype=torch.float32, device=device)
            opt = opt_cls(m1.parameters(), lr=1e-3)
            opt.add_param_group({"params": m2.parameters(), "lr": 5e-4})
            assert len(opt.param_groups) == 2
            init_ok = True
            loss = (
                m1(torch.randn(4, 64, dtype=torch.float32, device=device))
                + m2(torch.randn(4, 64, dtype=torch.float32, device=device))
            ).sum()
            loss.backward()
            opt.step()
            probes[label] = {"status": "pass", "init_and_add_param_group": "pass"}
        except Exception as exc:
            probes[label] = {
                "status": "blocked",
                "init_and_add_param_group": "pass" if init_ok else "blocked",
                "error": f"{type(exc).__name__}: {exc}",
            }

    return probes


def _compare_npz(candidate_arrays, oracle_npz_path):
    oracle = np.load(oracle_npz_path)
    parity = {}
    workflow_names = sorted({k.split("__", 1)[0] for k in candidate_arrays if k.endswith("__out")})
    for name in workflow_names:
        if f"{name}__out" not in oracle:
            continue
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
            entry["qdata_shape_match"] = bool(cq.shape == oq.shape)
            entry["qdata_dtype_match"] = bool(cq.dtype == oq.dtype)
            if cq.dtype != np.int32:
                entry["qdata_exact_match"] = bool(np.array_equal(cq, oq))
                entry["qdata_max_abs_diff"] = int(np.abs(cq.astype(np.int32) - oq.astype(np.int32)).max())
        if f"{name}__scale" in candidate_arrays and f"{name}__scale" in oracle:
            cs = candidate_arrays[f"{name}__scale"]
            os_ = oracle[f"{name}__scale"]
            entry["scale_max_abs_err"] = round(float(np.abs(cs - os_).max()), 8)
        if f"{name}__scale_and_zero" in candidate_arrays and f"{name}__scale_and_zero" in oracle:
            csz = candidate_arrays[f"{name}__scale_and_zero"]
            osz = oracle[f"{name}__scale_and_zero"]
            entry["scale_and_zero_max_abs_err"] = round(float(np.abs(csz - osz).max()), 8)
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
        expected_accel = args.device == "cuda"
        assert torch.accelerator.is_available() is expected_accel, (
            f"expected torch.accelerator.is_available() == {expected_accel}, got {torch.accelerator.is_available()}"
        )
        fallback_before = int(jt.core.backend_fallback_count())
        scope_cm = forbid_backend_fallbacks()
        runtime_info.update(
            {
                "issubclass_jt_var": issubclass(torch.Tensor, jt.Var),
                "torch_c_file": getattr(torch._C, "__file__", None),
                "jt_use_cuda": int(jt.flags.use_cuda),
                "accelerator_is_available": bool(torch.accelerator.is_available()),
                "current_accelerator": str(torch.accelerator.current_accelerator()),
                "hardware": torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu",
            }
        )
    else:
        runtime_info.update(
            {
                "torch_version": torch.__version__,
                "accelerator_is_available": bool(torch.accelerator.is_available()),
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
        if args.device == "cuda":
            x_1024_bf16 = _np_tensor(rng, (4, 1024), args.device, torch.bfloat16)
            int4_tile4d_cfg = Int4WeightOnlyConfig(
                group_size=32,
                int4_packing_format=Int4PackingFormat.TILE_PACKED_TO_4D,
            )
            workflows["int4_tile4d_bf16_linear"] = _run_model_workflow(
                "int4_tile4d_bf16_linear",
                _make_int4_linear_seq(args.device, torch.bfloat16),
                x_1024_bf16,
                int4_tile4d_cfg,
                Int4TilePackedTo4dTensor,
                save_arrays=arrays,
            )
            workflows["int4_tile4d_bf16_mlp"] = _run_model_workflow(
                "int4_tile4d_bf16_mlp",
                _make_int4_mlp(args.device, torch.bfloat16),
                x_1024_bf16,
                int4_tile4d_cfg,
                Int4TilePackedTo4dTensor,
                save_arrays=arrays,
            )
        else:
            workflows["cpu_int4pack_mm"] = _run_cpu_int4pack_op_check(save_arrays=arrays)
        workflows["tensor_ops_lifecycle"] = _run_lifecycle_checks(args.device)
        workflows["checkpoint_roundtrip"] = _run_checkpoint_checks(args.device)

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
