# Testing and validation

```bash
python tools/run_host_tests.py           # pins, task/scope model, example parsing (pytest)
python tools/check_package.py            # artifact check (after python -m build)
python tools/support_matrix.py --check   # pages match support/
```

Host contracts prove the pin is self-consistent, the task and scope model agree and
the examples parse; they prove nothing about a device. Device conclusions are recorded
on the [validation page](validation.en.md) at the depth `development.md` requires.
