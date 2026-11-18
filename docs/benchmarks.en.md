# Benchmarks

[Chinese](benchmarks.md) · [English](benchmarks.en.md)

This checkout has **no device measurement yet**; the table below only fixes the
convention and is filled in after the first real run.

Convention: same upstream version and commit, same input, dtype and seed, steady-state
median after warmup; the native reference is measured in an independent environment with
the same configuration; record the chip model and device count. The Jittor side must run
without fallback and with outputs on the claimed device.

| Task | Workload | Jittor median | Native median | Ratio |
|---|---|---|---|---|
| pending | pending | — | — | — |

Start from the task's example, for example:

```bash
python examples/quantization.py
```

The caller fixes the upstream version, device, dtype, seed and workload sizes on both
sides; only back-to-back pairs in the same window are comparable (machine load swings).
Cold start (first compilation) is excluded from steady state.
