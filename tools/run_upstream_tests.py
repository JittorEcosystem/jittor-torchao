#!/usr/bin/env python3
"""Run one selected official upstream suite from the pinned snapshot.

The snapshot under `upstream/snapshot/` is the provenance copy; the tests import
the pinned upstream package installed in this environment, never package code
copied into the repository. The evidence file is written outside the repository
and grants no support status by itself: review it and import with
`python tools/support_matrix.py --record ... --case ... --device ...`.
"""

import argparse
import datetime
import importlib.metadata
import json
import os
import pathlib
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parents[1]


def installed_versions(lock):
    names = ("jittor", "jittor-compat", lock["package"])
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="smoke")
    parser.add_argument("--device", default=os.environ.get("JITTOR_DEVICE", "cpu"))
    parser.add_argument("--evidence", type=pathlib.Path, required=True,
                        help="output path outside the repository")
    parser.add_argument("--hardware", default=os.environ.get("JITTOR_HARDWARE", ""),
                        help="measured chip model, not a vendor family")
    parser.add_argument("--pytest-arg", action="append", default=[])
    args = parser.parse_args(argv)
    lock = json.loads((ROOT / "upstream" / "lock.json").read_text(encoding="utf-8"))
    suites = json.loads((ROOT / "support" / "upstream-suites.json").read_text(encoding="utf-8"))["suites"]
    if args.suite not in suites:
        parser.error("unknown suite: " + args.suite)
    snapshot = ROOT / "upstream" / "snapshot"
    selected = list(suites[args.suite])
    for rel in selected:
        if not (snapshot / rel.split("::", 1)[0]).is_file():
            parser.error("missing snapshot file: " + rel)
    report = args.evidence.with_suffix(args.evidence.suffix + ".junit.xml")
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
               "--junitxml", str(report), *args.pytest_arg, *selected]
    code = subprocess.call(command, cwd=snapshot)
    nodes = []
    failed_nodes = []
    skipped_nodes = []
    counts = {"collected": 0, "passed": 0, "failed": 0, "skipped": 0, "errors": 0}
    if report.exists():
        for case in ET.parse(report).getroot().iter("testcase"):
            nodes.append("%s::%s" % (case.get("classname", ""), case.get("name", "")))
            counts["collected"] += 1
            tags = {child.tag for child in case}
            label = "%s::%s" % (case.get("classname", ""), case.get("name", ""))
            if "failure" in tags:
                counts["failed"] += 1
                failed_nodes.append(label)
            elif "error" in tags:
                counts["errors"] += 1
                failed_nodes.append(label)
            elif "skipped" in tags:
                counts["skipped"] += 1
                skipped_nodes.append(label)
            else:
                counts["passed"] += 1
    evidence = {
        "schema_version": 1,
        "backend": "jittor",
        "device": args.device,
        "hardware": args.hardware,
        "suite": args.suite,
        "suites": {args.suite: suites[args.suite]},
        "command": command,
        "exit_code": code,
        "nodes": nodes,
        "failed_nodes": failed_nodes,
        "skipped_nodes": skipped_nodes,
        "upstream_commit": lock["commit"],
        "upstream_version": lock["version"],
        "versions": installed_versions(lock),
        "recorded_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        **counts,
    }
    args.evidence.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print("exit %d, %d collected, %d passed, %d failed, %d skipped"
          % (code, counts["collected"], counts["passed"], counts["failed"], counts["skipped"]))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
