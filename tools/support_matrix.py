#!/usr/bin/env python3
"""Render the support and validation pages, and import reviewed evidence.

Sources: `support/scope.json` (cases and per-backend status), `support/tasks.json`
(official upstream example per task), `support/upstream-suites.json` (selected
official test suites), `support/results.json` (reviewed evidence) and
`upstream/lock.json` (source pin, example inventory, snapshot hashes).

`--check` fails when the pages or the snapshot are stale; `--record` imports one
completed run written by `tools/run_upstream_tests.py`.
"""

import argparse
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEVICES = ("cpu", "cuda", "rocm", "ascend")
STATUSES = ("unverified", "bounded_pass", "blocked", "not_applicable")
COLUMNS = ("CPU", "NVIDIA / CUDA", "AMD / ROCm", "Ascend")

LABELS = {
    "zh": {
        "support": "功能与芯片支持",
        "validation": "验证记录",
        "tasks": "任务",
        "unit": "单测",
        "device": "设备",
        "result": "结果",
        "scope": "未覆盖范围",
        "unverified": "未验证",
        "bounded_pass": "已验证",
        "blocked": "阻塞",
        "not_applicable": "不适用",
        "intro": "单测优先；其余按常用核心任务排序。状态是声明的支持边界，只有在绑定当前 pin 的真实执行记录之后才会变成已验证。",
        "val_intro": "与支持表由同一份范围和证据生成，每项任务有固定章节。",
        "host": "已记录 host：%d 项通过、%d 项跳过（`python tools/run_host_tests.py`）。仅 pin、任务/范围模型、上游快照与打包契约，不是设备验收。",
        "all_unverified": "全部配置未验证",
        "no_config": "尚未登记配置",
        "example": "上游示例",
        "entry": "入口",
        "evidence": "证据：`support/results.json` 的 `%s`（`python tools/run_upstream_tests.py` 生成）。",
    },
    "en": {
        "support": "Feature and hardware support",
        "validation": "Validation",
        "tasks": "Task",
        "unit": "Unit tests",
        "device": "Device",
        "result": "Result",
        "scope": "Uncovered",
        "unverified": "Unverified",
        "bounded_pass": "Verified",
        "blocked": "Blocked",
        "not_applicable": "Not applicable",
        "intro": "Unit tests first, then the common core tasks. A state is the declared support boundary; it becomes verified only after a real run bound to the current pin.",
        "val_intro": "Rendered from the same scope and evidence as the support table; every task has a fixed section.",
        "host": "Recorded host: %d passed, %d skipped (`python tools/run_host_tests.py`). Pins, the task/scope model, the upstream snapshot and packaging only; no device acceptance.",
        "all_unverified": "All configurations unverified",
        "no_config": "No configuration registered",
        "example": "Upstream example",
        "entry": "Entry",
        "evidence": "Evidence: `%s` in `support/results.json` (written by `python tools/run_upstream_tests.py`).",
    },
}


def load():
    read = lambda name: json.loads((ROOT / name).read_text(encoding="utf-8"))
    return (read("support/scope.json"), read("support/tasks.json"), read("support/results.json"),
            read("upstream/lock.json"), read("compatibility.json"),
            read("support/upstream-suites.json"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(scope, tasks, results, lock, compat, suites):
    if compat["upstream"]["commit"] != lock["commit"]:
        raise ValueError("compatibility.json and upstream/lock.json disagree on the commit")
    if compat["upstream"]["version"] != lock["version"]:
        raise ValueError("compatibility.json and upstream/lock.json disagree on the version")
    snapshot = ROOT / lock.get("snapshot_root", "upstream/snapshot")
    if set(tasks) != set(lock.get("examples", {})):
        raise ValueError("support/tasks.json must map exactly the upstream examples in upstream/lock.json")
    for rel, expected in lock.get("files", {}).items():
        path = snapshot / rel
        if not path.is_file():
            raise ValueError("missing snapshot file: " + rel)
        if digest(path) != expected:
            raise ValueError("snapshot file differs from the lock: " + rel)
    license_info = lock.get("license") or {}
    if license_info:
        path = snapshot / license_info["path"]
        if not path.is_file() or digest(path) != license_info["sha256"]:
            raise ValueError("snapshot licence differs from the lock")
    for name, paths in suites.get("suites", {}).items():
        if not paths:
            raise ValueError("empty official suite: " + name)
        for rel in paths:
            if not (snapshot / rel).is_file():
                raise ValueError("suite " + name + " names a file outside the snapshot: " + rel)
    by_id = {}
    for case in scope["cases"] + scope.get("upstream_features", []):
        if case["id"] in by_id:
            raise ValueError("duplicate case " + case["id"])
        by_id[case["id"]] = case
        if set(case["backends"]) != set(DEVICES):
            raise ValueError("case " + case["id"] + " must list every backend")
        for device, claim in case["backends"].items():
            if claim["status"] not in STATUSES:
                raise ValueError("invalid status in " + case["id"] + "/" + device)
            if claim["status"] != "unverified" and not claim.get("scope"):
                raise ValueError("case " + case["id"] + "/" + device + " needs a recorded scope")
            if claim["status"] == "bounded_pass":
                record = results.get("official_runs", {}).get(claim.get("run_id"))
                if not record or record.get("exit_code") != 0:
                    raise ValueError("bounded_pass needs a successful evidence record: " + case["id"] + "/" + device)
    if set(tasks) != {case.get("example") for case in by_id.values()}:
        raise ValueError("every case needs exactly one upstream example and vice versa")
    for path, title in tasks.items():
        if not title.get("zh") or not title.get("en"):
            raise ValueError("task needs both languages: " + path)
    return by_id


def record(path, case_id, device, hardware, scope, results):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("backend") != "jittor" or data.get("device") != device:
        raise ValueError("evidence backend/device differs from the claim")
    if data.get("exit_code") != 0 or data.get("failed") or data.get("skipped"):
        raise ValueError("evidence has failures or skips; it cannot grant acceptance")
    if not data.get("nodes"):
        raise ValueError("evidence has no executed nodes")
    if data.get("upstream_commit") != json.loads((ROOT / "upstream" / "lock.json").read_text())["commit"]:
        raise ValueError("evidence used a different upstream commit")
    measured = data.get("hardware") or ""
    if hardware and hardware != measured:
        raise ValueError("--hardware must equal the measured identity")
    if not measured:
        raise ValueError("evidence records no hardware identity")
    run_id = case_id + ":" + device
    results["official_runs"][run_id] = data
    case = next(c for c in scope["cases"] if c["id"] == case_id)
    if case["backends"][device]["status"] not in ("unverified", "bounded_pass"):
        raise ValueError("cannot upgrade a claim with status " + case["backends"][device]["status"])
    case["backends"][device] = {"status": "bounded_pass", "run_id": run_id, "hardware": measured,
                                "scope": "official suite " + ",".join(sorted(data.get("suites", {})) or [data.get("suite", "")])}
    return True


def link(lock, path):
    kind = lock["examples"][path]
    return "%s/%s/%s/%s" % (lock["repository"], "tree" if kind == "dir" else "blob",
                            lock["commit"], path)


def device_label(device):
    return {"cpu": "CPU", "cuda": "NVIDIA / CUDA", "rocm": "AMD / ROCm", "ascend": "Ascend"}[device]


def support_page(scope, tasks, results, lock, compat, suites, language):
    words = LABELS[language]
    host = results.get("host", {})
    host_ok = host.get("passed", 0) > 0 and host.get("skipped", 0) == 0
    lines = ["# " + words["support"], "", "[中文](support.md) · [English](support.en.md)", "",
             words["intro"], "",
             "| " + words["tasks"] + " | " + " | ".join(COLUMNS) + " |",
             "| --- | --- | --- | --- | --- |"]
    cells = [words["bounded_pass"] if (host_ok and device == "cpu") else words["unverified"]
             for device in DEVICES]
    lines.append("| [" + words["unit"] + "](testing.md) | " + " | ".join(cells) + " |")
    by_example = {case.get("example"): case for case in scope["cases"]}
    for path in tasks:
        case = by_example[path]
        title = tasks[path][language]
        cells = [words[case["backends"][device]["status"]] for device in DEVICES]
        lines.append("| [%s](%s) | %s |" % (title, link(lock, path), " | ".join(cells)))
    return "\n".join(lines) + "\n"


def validation_page(scope, tasks, results, lock, compat, suites, language):
    words = LABELS[language]
    host = results.get("host", {})
    host_ok = host.get("passed", 0) > 0 and host.get("skipped", 0) == 0
    lines = ["# " + words["validation"], "", "[中文](validation.md) · [English](validation.en.md)", "",
             words["val_intro"], "", "[支持范围](support.md) · [测试说明](testing.md)", "",
             '<a id="unit-tests"></a>', "", "## " + words["unit"], "",
             words["host"] % (host.get("passed", 0), host.get("skipped", 0)), "",
             "| " + words["device"] + " | " + words["result"] + " |", "| --- | --- |"]
    for device in DEVICES:
        state = words["bounded_pass"] if (host_ok and device == "cpu") else words["unverified"]
        lines.append("| %s | %s |" % (device_label(device), state))
    by_example = {case.get("example"): case for case in scope["cases"]}
    for path in tasks:
        case = by_example[path]
        title = tasks[path][language]
        lines += ["", '<a id="%s"></a>' % case["id"], "", "## " + title, "",
                  "%s: [`%s`](%s)" % (words["example"], path, link(lock, path))]
        if case.get("entry"):
            lines += ["", "%s: `%s`" % (words["entry"], case["entry"])]
        lines += ["",
                  "| " + words["device"] + " | " + words["result"] + " | " + words["scope"] + " |",
                  "| --- | --- | --- |"]
        for device in DEVICES:
            claim = case["backends"][device]
            state = words[claim["status"]]
            scope_text = claim.get("scope")
            if isinstance(scope_text, dict):
                scope_text = scope_text[language]
            uncovered = scope_text or (words["all_unverified"] if claim["status"] == "unverified"
                                       else words["no_config"])
            lines.append("| %s | %s | %s |" % (device_label(device), state, uncovered))
            if claim.get("run_id"):
                lines.append("")
                lines.append(words["evidence"] % claim["run_id"])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--record", type=pathlib.Path, help="import one completed run")
    parser.add_argument("--case")
    parser.add_argument("--device", choices=DEVICES)
    parser.add_argument("--hardware")
    args = parser.parse_args(argv)
    scope, tasks, results, lock, compat, suites = load()
    changed = False
    if args.record:
        if not (args.case and args.device):
            parser.error("--record needs --case and --device")
        changed = record(args.record, args.case, args.device, args.hardware, scope, results)
        (ROOT / "support" / "scope.json").write_text(
            json.dumps(scope, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (ROOT / "support" / "results.json").write_text(
            json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    check(scope, tasks, results, lock, compat, suites)
    pages = {}
    for language in ("zh", "en"):
        suffix = "" if language == "zh" else ".en"
        pages[ROOT / "docs" / ("support" + suffix + ".md")] = support_page(
            scope, tasks, results, lock, compat, suites, language)
        pages[ROOT / "docs" / ("validation" + suffix + ".md")] = validation_page(
            scope, tasks, results, lock, compat, suites, language)
    failed = False
    for path, text in pages.items():
        if args.check and not changed:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                print("stale: " + str(path), file=sys.stderr)
                failed = True
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
