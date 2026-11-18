# Development

- No upstream code is modified or copied here: examples are registered as path plus entry
  point and run inside the upstream checkout.
- Change the pin in `compatibility.json`, `jittor_torchao/pins.py` and `upstream/lock.json`
  together, or the host contract fails.
- Adding a task means registering the upstream path in `upstream/lock.json` under
  `examples`, adding its title to `support/tasks.json` and a case with the same id to
  `support/scope.json`.
- After a real run, update the case's device status and record the evidence in
  `support/results.json`.
- Run `tools/run_host_tests.py` and `tools/check_package.py` before publishing.
