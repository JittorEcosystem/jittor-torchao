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


def measured_hardware(device=None):
    """Read the hardware identity from the platform tool, not from a typed label."""
    import re
    if device == "cpu":
        try:
            out = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=30).stdout
            match = re.search(r"Model name:\s*(.+)", out)
            if match:
                return match.group(1).strip(), out[:4000]
        except Exception:
            pass
        return "", ""
    if device == "ascend":
        commands = (["npu-smi", "info"],)
    elif device == "cuda":
        commands = (["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],)
    else:
        commands = (["npu-smi", "info"],
                    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    for command in commands:
        try:
            out = subprocess.run(command, capture_output=True, text=True, timeout=30).stdout
        except Exception:
            continue
        match = re.search(r"\b(910[A-Z]?\d*[A-Z0-9-]*)\b", out)
        if match:
            return "Ascend " + match.group(1), out[:4000]
        match = re.search(r"(NVIDIA[^\n,]+)", out)
        if match:
            return match.group(1).strip(), out[:4000]
    return "", ""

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
    framework = json.loads((ROOT / "compatibility.json").read_text(encoding="utf-8"))["framework_source"]
    probed, probe_output = measured_hardware(args.device)
    if args.hardware and probed and args.hardware != probed:
        parser.error("--hardware %r differs from the measured %r" % (args.hardware, probed))
    hardware = args.hardware or probed
    if not hardware:
        parser.error("no hardware identity: pass --hardware or make npu-smi/nvidia-smi available")
    suite_document = json.loads((ROOT / "support" / "upstream-suites.json").read_text(encoding="utf-8"))
    suites = suite_document["suites"]
    not_applicable_map = suite_document.get("not_applicable", {})
    if args.suite not in suites:
        parser.error("unknown suite: " + args.suite)
    platform_skips = suite_document.get("run_platform_skips", [])
    run_env = None
    platform_args = []
    if platform_skips:
        import os as _os
        run_env = dict(_os.environ)
        run_env["JITTOR_RUN_PLATFORM_SKIPS"] = "\n".join(platform_skips)
        run_env["PYTHONPATH"] = str(ROOT / "tools") + (
            _os.pathsep + run_env["PYTHONPATH"] if run_env.get("PYTHONPATH") else "")
        platform_args = ["-p", "platform_skips"]
    snapshot = ROOT / "upstream" / "snapshot"
    selected = list(suites[args.suite])
    for rel in selected:
        if not (snapshot / rel.split("::", 1)[0]).is_file():
            parser.error("missing snapshot file: " + rel)
    report = args.evidence.with_suffix(args.evidence.suffix + ".junit.xml")
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
               "--junitxml", str(report), *args.pytest_arg, *platform_args, *selected]
    code = subprocess.call(command, cwd=snapshot, env=run_env)
    nodes = []
    failed_nodes = []
    skipped_nodes = []
    not_applicable_nodes = []
    counts = {"collected": 0, "passed": 0, "failed": 0, "skipped": 0, "errors": 0,
              "not_applicable_count": 0}
    if report.exists():
        for case in ET.parse(report).getroot().iter("testcase"):
            label = "%s::%s" % (case.get("classname", ""), case.get("name", ""))
            tags = {child.tag for child in case}
            excluded = None
            if tags & {"failure", "error", "skipped"}:
                excluded = next((reason for key, reason in not_applicable_map.items()
                                 if key in label), None)
            if excluded is not None:
                not_applicable_nodes.append({"node": label, "reason": excluded})
                counts["not_applicable_count"] += 1
                continue
            nodes.append(label)
            counts["collected"] += 1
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
    recorded_command = ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "--junitxml", report.name, *args.pytest_arg, *platform_args, *selected]
    evidence = {
        "schema_version": 1,
        "backend": "jittor",
        "device": args.device,
        "hardware": hardware,
        "hardware_source": "probe" if probed else "argument",
        "hardware_probe": probe_output,
        "framework_commit": framework.get("commit"),
        "framework_repository": framework.get("repository"),
        "integration_branch": framework.get("integration_branch"),
        "suite": args.suite,
        "suites": {args.suite: suites[args.suite]},
        "command": recorded_command,
        "exit_code": code,
        "nodes": nodes,
        "failed_nodes": failed_nodes,
        "skipped_nodes": skipped_nodes,
        "not_applicable": not_applicable_nodes,
        "platform_skip_override": platform_skips,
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
