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
| Jittor core | 2.0.2 / `dd7540eca7a6` |
| jittor-compat | 2.0.2 / `dd7540eca7a6` |
| This adapter | 2.0.0.dev1 (development) |

**10 host contracts and tooling tests** pass (pin agreement, task/scope
model, documentation rendering and packaging); `support/tasks.json` registers
1 **official upstream examples at the pinned commit** (paths on the [support page](docs/support.en.md)). Device states and
evidence live on the [support](docs/support.en.md) and [validation](docs/validation.en.md)
pages: every state binds a run for the current pin or names its blocker, and the
upgrade rules are in `docs/development.md`.

## Getting started

1. Build a standalone Jittor environment and enable compat as in [Quickstart](docs/quickstart.en.md).
2. Run the official examples in an upstream checkout at the pinned commit `917da9cd`;
   the task list and links are on the [support page](docs/support.en.md).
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
upstream/             the pinned source, example inventory, official test snapshot and selections
tests/                adapter tests
examples/             the repository's minimal integration example
support/              the support declaration, task map and current evidence
tools/                tests, support-page rendering, packaging check
docs/                 user and maintainer documentation
```

Tasks point at official upstream examples; no example code is copied into this
repository. The integration code and its tests stay here. Every downstream project
keeps its own repository; general compute fixes go back to Jittor and Torch semantics
go back to compat.

[License](LICENSE.txt) · [Official torchao](https://github.com/pytorch/ao)
