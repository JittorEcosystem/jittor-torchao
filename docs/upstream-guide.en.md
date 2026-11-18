# Upstream guide

Upstream: https://github.com/pytorch/ao @ `917da9cd03b4f7c3653987b7cd73d1beeb1b5807` (v0.18.0).

- The official tests live in the upstream checkout (`tests/` or `test/`); run them the
  upstream way;
- `tools/run_upstream_tests.py` only fixes the command so a run can be recorded;
- Failures are recorded as upstream defects here, never worked around.
