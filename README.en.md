# Jittor torchao

[English](README.md) · [Documentation](docs/index.en.md)

A **Jittor + jittor-compat** integration for the pinned **torchao**. After installing
and enabling the Jittor front end, keep using the official API within the declared
support boundary; this repository owns the integration boundary and the evidence, and
modifies no upstream code.

## Versions and status

| Component | Pinned version |
|---|---|
| torchao | v0.18.0 / `917da9cd` |
| Jittor core | 2.0.2 / `0a23c241` |
| jittor-compat | 2.0.2 / `0a23c241` |
| This adapter | 2.0.0.dev1 (development) |

**8 host contracts and tooling tests** pass (pin agreement, task/scope model,
example parsing, documentation rendering and packaging); the 1 official-API
examples under `examples/` are registered as tasks, but this checkout has **not been
validated on a device** — CPU, CUDA, ROCm and Ascend carry no execution record.
[Feature and hardware support](docs/support.en.md) declares the boundary only; any
usability claim needs a real run as `docs/development.md` requires.

## Getting started

1. Build a standalone Jittor environment and enable compat as in [Quickstart](docs/quickstart.en.md).
2. Install torchao at the pinned commit and keep using the official API; `examples/`
   is the smallest starting point.
3. Once the boundary is clear, measure the common tasks as in [Benchmarks](docs/benchmarks.en.md).

## Documentation

| I want to | Entry |
|---|---|
| install and run it once | [Quickstart](docs/quickstart.en.md) |
| check whether a feature or chip is supported | [Support](docs/support.en.md) |
| see the selected configuration and its evidence | [Validation](docs/validation.en.md) |
| run the tests and see the current acceptance | [Testing](docs/testing.en.md) |
| compare latency and throughput | [Benchmarks](docs/benchmarks.en.md) |
| upgrade the adapter or create another library's | [Development](docs/development.en.md) |

## Layout

```text
jittor_torchao/   the torchao adapter code and the pin
upstream/             the pinned official source and test selections
tests/                adapter tests
examples/             minimal official-API examples
support/              the support declaration, task map and current evidence
tools/                tests, support-page rendering, packaging check
docs/                 user and maintainer documentation
```

Every downstream project keeps its own repository; general compute fixes go back to
Jittor and Torch semantics go back to compat. This repository maintains the integration
code and this library's own tests.

[License](LICENSE.txt) · [Official torchao](https://github.com/pytorch/ao)
