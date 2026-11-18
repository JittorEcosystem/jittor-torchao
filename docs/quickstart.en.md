# Quickstart

1. Install Jittor `2.0.2` (`0a23c2410cf3571e15200466b4caf4019f90d8cf`) and enable `jittor.compat` (`JITTOR_TORCH_SHIM=1`);
2. Install upstream `torchao` at `https://github.com/pytorch/ao` @ `917da9cd03b4f7c3653987b7cd73d1beeb1b5807`;
3. Keep using the official API; no runtime patch from this repository is involved;
4. Run the [upstream tests](upstream-guide.en.md) once and record the environment,
   device count and result on the [validation page](validation.en.md).

Why this repository exists: Quantisation (int8/int4, affine quant) is still a blank on Ascend; torchao is the reference implementation on the PyTorch side.

This checkout has not been validated on a device; commands follow the upstream
documentation.
