# Quickstart

1. Install Jittor `2.0.2` (`e172580fd985390d48e83df4458d2a8436240213`) and enable `jittor.compat` (`JITTOR_TORCH_SHIM=1`);
2. Check out upstream `https://github.com/pytorch/ao` at the pinned commit `917da9cd03b4f7c3653987b7cd73d1beeb1b5807`;
3. Confirm the integration with `python examples/minimal.py`, then run the official
   examples inside that checkout as their own documentation says (task list and entry
   points on the [support page](support.en.md));
4. Run the [upstream tests](upstream-guide.en.md) once and record the environment,
   device count and result on the [validation page](validation.en.md).

Why this repository exists: Quantisation (int8/int4, affine quant) is still a blank on Ascend; torchao is the reference implementation on the PyTorch side.

This checkout has not been validated on a device; commands follow the upstream
documentation.
