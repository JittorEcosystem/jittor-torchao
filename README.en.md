# Jittor torchao

[English](README.md) · [Documentation](docs/index.en.md)

Provides a **Jittor + jittor.compat** integration for the pinned **torchao**: after
installing and enabling compat, keep using the official API and the official tests.
This repository owns only the pin, the host contracts and the validation state; no
upstream code is modified.

## Versions

| Component | Pinned version |
| --- | --- |
| This package | `2.0.0.dev1` |
| torchao | v0.18.0 / `917da9cd` |
| Jittor core | `2.0.2` / `0a23c241` |
| jittor-compat | `2.0.2` / `0a23c241` |

This checkout has **not been validated on a device**: the validation page records the
pin and the declared boundary only, and any usability claim has to be backed by a real
run as `docs/development.md` requires.

## Three steps

1. Build a standalone Jittor environment and enable the compat shim as in [Quickstart](docs/quickstart.en.md).
2. Install torchao at the pinned commit and keep using the official API.
3. Run `python tools/run_host_tests.py` and `python tools/check_package.py`.

## Documentation

| I want to | Entry |
| --- | --- |
| install and run it once | [Quickstart](docs/quickstart.en.md) |
| run the upstream tests | [Upstream guide](docs/upstream-guide.en.md) |
| host contracts | [Testing](docs/testing.en.md) |
| support boundary | [Support](docs/support.en.md) |
| validation state | [Validation](docs/validation.en.md) |
| maintain this repository | [Development](docs/development.en.md) |

## Layout

```text
jittor_torchao/     the pin and its version notes
tests/        host contracts
tools/        host tests, support-page rendering, packaging check
support/      task order and the support declaration
docs/         user and maintainer documentation
```

Every downstream project keeps its own repository; general compute fixes go back to
Jittor and Torch semantics go back to compat.

[License](LICENSE.txt)
