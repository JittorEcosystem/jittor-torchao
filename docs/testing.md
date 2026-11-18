# 测试

```bash
python tools/run_host_tests.py           # pin 与主机契约（pytest）
python tools/check_package.py            # 打包产物检查（需要先 python -m build）
python tools/support_matrix.py --check   # 支持页是否与 support/tasks.json 一致
```

主机契约只证明 pin 自洽、文档一致；它不证明任何设备能力。
