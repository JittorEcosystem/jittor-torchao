# Testing

```bash
python tools/run_host_tests.py           # pins and host contracts (pytest)
python tools/check_package.py            # artifact check (after python -m build)
python tools/support_matrix.py --check   # support pages match support/tasks.json
```

Host contracts prove the pin is self-consistent and the pages agree with it; they
prove nothing about a device.
