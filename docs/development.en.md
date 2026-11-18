# Development

- No upstream code is modified here: defects in the upstream package or Jittor are
  reported with evidence instead of worked around.
- Change the pin in `compatibility.json`, `jittor_torchao/pins.py` and `upstream/lock.json`
  together, or the host contract fails.
- After a real run, update the matching case in `support/scope.json` and record the
  evidence in `support/results.json`; `tools/support_matrix.py --check` keeps the pages
  in step.
- Adding a task means adding a minimal official-API example under `examples/` and
  registering its title in `support/tasks.json`.
- Run `tools/run_host_tests.py` and `tools/check_package.py` before publishing.
