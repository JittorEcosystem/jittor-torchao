"""What this integration is pinned against."""

from importlib.resources import files
import json
import pathlib

PACKAGE = "jittor-torchao"
MODULE = "jittor_torchao"
VERSION = "2.0.0.dev1"

FRAMEWORK_REPOSITORY = "https://github.com/Jittor/jittor"
FRAMEWORK_COMMIT = "062d595e9d62e84141e864ba2670e4aeddcf0037"
FRAMEWORK_VERSION = "2.0.2"
REQUIRED_FRAMEWORK_CAPABILITY = "backend_compute_stream_acquire"

UPSTREAM_PACKAGE = "torchao"
UPSTREAM_REPOSITORY = "https://github.com/pytorch/ao"
UPSTREAM_VERSION = "v0.18.0"
UPSTREAM_COMMIT = "917da9cd03b4f7c3653987b7cd73d1beeb1b5807"


def compatibility():
    path = files(__package__).joinpath("compatibility.json")
    if not path.is_file():
        path = pathlib.Path(__file__).resolve().parents[1] / "compatibility.json"
    return json.loads(path.read_text(encoding="utf-8"))


def describe_versions():
    return {
        "framework": FRAMEWORK_VERSION,
        "framework_commit": FRAMEWORK_COMMIT,
        "upstream": UPSTREAM_VERSION,
        "upstream_commit": UPSTREAM_COMMIT,
    }


def _normalise(version):
    version = str(version or "")
    return version[1:] if version[:1] in ("v", "V") else version


def verify_runtime(versions):
    """Reject an installed set that differs from the pin.

    `versions` maps distribution name to the installed version string, for example
    {"jittor": "2.0.2", "jittor-compat": "2.0.2", "<upstream>": "<version>"}.
    Returns True or raises RuntimeError listing every mismatch.
    """
    expected = {
        "jittor": FRAMEWORK_VERSION,
        "jittor-compat": FRAMEWORK_VERSION,
        UPSTREAM_PACKAGE: UPSTREAM_VERSION,
    }
    problems = []
    for name, want in expected.items():
        got = versions.get(name)
        if got is None:
            problems.append("%s is not installed" % name)
            continue
        if _normalise(want) in ("master", "main"):
            continue
        if _normalise(got) != _normalise(want):
            problems.append("%s is %s, pinned %s" % (name, got, want))
    if problems:
        raise RuntimeError("; ".join(problems))
    return True
