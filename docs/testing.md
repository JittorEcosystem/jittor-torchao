# 测试与验证

```bash
python tools/run_host_tests.py           # pin、任务/范围模型与上游示例清单（pytest）
python tools/check_package.py            # 打包产物检查（需要先 python -m build）
python tools/support_matrix.py --check   # 支持页/验证页与上游快照是否一致
python tools/run_upstream_tests.py --suite smoke --device cuda --evidence "$STATE/smoke-cuda.json"
python tools/run_upstream_tests.py --suite models --device cuda --evidence "$STATE/models-cuda.json"
python tools/run_upstream_tests.py --suite quant_primitives --device cuda --evidence "$STATE/quant_primitives-cuda.json"
python tools/run_upstream_tests.py --suite base_tensor --device cuda --evidence "$STATE/base_tensor-cuda.json"
python tools/run_upstream_tests.py --suite base_tensor_accel --device cuda --evidence "$STATE/base_tensor_accel-cuda.json"
python tools/run_upstream_tests.py --suite int8_kernels --device cuda --evidence "$STATE/int8_kernels-cuda.json"
python tools/verify_quantize_workflows.py --device cuda --probe-blockers --out "$STATE/e2e-cuda.json"
```

主机契约只证明 pin 自洽、任务与范围模型一致、任务路径确实登记在上游示例清单里；
它不证明任何设备能力。设备结论按[开发与维护](development.md)的验收等级记录到
[验证记录](validation.md)。
