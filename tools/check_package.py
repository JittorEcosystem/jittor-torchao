#!/usr/bin/env python3
"""Check a built artifact carries the pinned metadata and nothing else.

Usage: python tools/check_package.py <artifacts-dir>
"""

from email import message_from_bytes
import json
import pathlib
import re
import sys
import tarfile
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
NAME = "jittor_torchao"


def _contents(path):
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            metadata_path, = (name for name in names if name.endswith(".dist-info/METADATA"))
            metadata = message_from_bytes(archive.read(metadata_path))
            lock_path = f"{NAME}/compatibility.json"
            lock = archive.read(lock_path) if lock_path in names else None
            return names, metadata.get_all("Requires-Dist", []), lock
    with tarfile.open(path) as archive:
        return archive.getnames(), None, None


def main(argv):
    directory = pathlib.Path(argv[1]) if len(argv) > 1 else ROOT / "dist"
    artifacts = sorted([*directory.glob("*.whl"), *directory.glob("*.tar.gz")])
    if not artifacts:
        print("no artifacts under %s" % directory, file=sys.stderr)
        return 1
    lock_bytes = (ROOT / "compatibility.json").read_bytes()
    source = json.loads(lock_bytes)["framework_source"]
    repository = source.get("upstream_repository", source["repository"])
    repository = repository.removeprefix("https://github.com/").rstrip("/")
    archive_url = f"https://codeload.github.com/{repository}/tar.gz/{source['commit']}"
    expected = [f"jittor @ {archive_url}", f"jittor-compat @ {archive_url}#subdirectory=compat"]
    failed = False
    for artifact in artifacts:
        names, requirements, packaged_lock = _contents(artifact)
        if requirements is not None:
            if packaged_lock != lock_bytes:
                print(f"{artifact.name}: missing or mismatched packaged compatibility.json", file=sys.stderr)
                failed = True
            framework = sorted(
                requirement for requirement in requirements
                if re.match(r"^jittor(?:[-_]compat)?(?:[\s@\[=<>!~;]|$)", requirement, re.IGNORECASE)
            )
            if framework != expected:
                print(f"{artifact.name}: expected framework pins {expected}, found {framework}", file=sys.stderr)
                failed = True
        package = [name for name in names if NAME in name and name.endswith(".py")]
        if not package:
            print("%s: no %s modules" % (artifact.name, NAME), file=sys.stderr)
            failed = True
        data = [name for name in names if "/tests/" in name or name.startswith("tests/")]
        if data:
            print("%s: ships test files (%s)" % (artifact.name, data[0]), file=sys.stderr)
            failed = True
        print("%s: %d files, %d in the package" % (artifact.name, len(names), len(package)))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
