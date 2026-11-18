#!/usr/bin/env python3
"""Print the pins this checkout carries; imports no runtime and no network."""

import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main():
    data = json.loads((ROOT / "compatibility.json").read_text(encoding="utf-8"))
    lock = json.loads((ROOT / "upstream" / "lock.json").read_text(encoding="utf-8"))
    framework = data["framework_source"]
    upstream = data["upstream"]
    if lock["commit"] != upstream["commit"] or lock["version"] != upstream["version"]:
        raise SystemExit("upstream/lock.json disagrees with compatibility.json")
    print("package      %s %s" % (data["package"], data["version"]))
    print("framework    %s @ %s" % (framework["version"], framework["commit"]))
    print("capability   %s" % framework.get("required_capability", "-"))
    print("%-12s %s @ %s" % (upstream["package"], upstream["version"], upstream["commit"]))


if __name__ == "__main__":
    main()
