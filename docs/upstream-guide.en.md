# Upstream guide

Upstream: https://github.com/pytorch/ao @ `917da9cd03b4f7c3653987b7cd73d1beeb1b5807` (v0.18.0).

- The official tests live in the upstream checkout (`tests/` or `test/`); run them the
  upstream way;
- No upstream snapshot is vendored here: `upstream/lock.json` fixes the source and
  `support/upstream-suites.json` records runnable selections; see `upstream/README.md`
  for why;
- Failures are recorded as upstream defects here, never worked around.
