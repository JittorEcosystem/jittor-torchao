# Testing and validation

```bash
python tools/run_host_tests.py           # pins, task/scope model, upstream example inventory (pytest)
python tools/check_package.py            # artifact check (after python -m build)
python tools/support_matrix.py --check   # pages and snapshot match support/
python tools/run_upstream_tests.py --suite smoke --device cuda --evidence "$STATE/smoke-cuda.json"
python tools/run_upstream_tests.py --suite models --device cuda --evidence "$STATE/models-cuda.json"
python tools/run_upstream_tests.py --suite quant_primitives --device cuda --evidence "$STATE/quant_primitives-cuda.json"
python tools/run_upstream_tests.py --suite base_tensor --device cuda --evidence "$STATE/base_tensor-cuda.json"
python tools/run_upstream_tests.py --suite base_tensor_accel --device cuda --evidence "$STATE/base_tensor_accel-cuda.json"
python tools/run_upstream_tests.py --suite int8_kernels --device cuda --evidence "$STATE/int8_kernels-cuda.json"
python tools/verify_quantize_workflows.py --device cuda --probe-blockers --out "$STATE/e2e-cuda.json"
```

Host contracts prove the pin is self-consistent, the task and scope model agree and
every task path is registered in the upstream example inventory; they prove nothing
about a device. Device conclusions are recorded on the [validation page](validation.en.md)
at the depth `development.md` requires.
