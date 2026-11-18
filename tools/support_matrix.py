#!/usr/bin/env python3
"""Render the support and validation pages from support/scope.json and support/tasks.json.

`support/tasks.json` maps every official upstream example to its bilingual title;
`support/scope.json` declares each case with its per-backend status; `upstream/lock.json`
records each example's path, kind and entry point. Both languages render from the same
data. `--check` fails when a page is stale.
"""

import argparse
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
        "intro": "单测优先；其余按常用核心任务排序。状态是声明的支持边界，不是本 checkout 跑过的结果。",
        "val_intro": "与支持表由同一份范围和证据生成，每项任务有固定章节。",
        "host": "已记录 host：%d 项通过、%d 项跳过（`python tools/run_host_tests.py`）。仅 pin、任务/范围模型、上游示例清单与打包契约，不是设备验收。",
        "all_unverified": "全部配置未验证",
        "no_config": "尚未登记配置",
        "example": "上游示例",
        "entry": "入口",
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
        "intro": "Unit tests first, then the common core tasks. A state is the declared support boundary, not what this checkout has run.",
        "val_intro": "Rendered from the same scope and evidence as the support table; every task has a fixed section.",
        "host": "Recorded host: %d passed, %d skipped (`python tools/run_host_tests.py`). Pins, the task/scope model, the upstream example inventory and packaging only; no device acceptance.",
        "all_unverified": "All configurations unverified",
        "no_config": "No configuration registered",
        "example": "Upstream example",
        "entry": "Entry",
    },
}


def load():
    scope = json.loads((ROOT / "support" / "scope.json").read_text(encoding="utf-8"))
    tasks = json.loads((ROOT / "support" / "tasks.json").read_text(encoding="utf-8"))
    results = json.loads((ROOT / "support" / "results.json").read_text(encoding="utf-8"))
    lock = json.loads((ROOT / "upstream" / "lock.json").read_text(encoding="utf-8"))
    compat = json.loads((ROOT / "compatibility.json").read_text(encoding="utf-8"))
    return scope, tasks, results, lock, compat


def check(scope, tasks, results, lock, compat):
    if compat["upstream"]["commit"] != lock["commit"]:
        raise ValueError("compatibility.json and upstream/lock.json disagree on the commit")
    if compat["upstream"]["version"] != lock["version"]:
        raise ValueError("compatibility.json and upstream/lock.json disagree on the version")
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
            if isinstance(claim.get("scope"), dict) and set(claim["scope"]) != {"zh", "en"}:
                raise ValueError("case " + case["id"] + "/" + device + " needs both languages in scope")
    if set(tasks) != set(lock.get("examples", {})):
        raise ValueError("support/tasks.json must map exactly the upstream examples in upstream/lock.json")
    if set(tasks) != {case.get("example") for case in by_id.values()}:
        raise ValueError("every case needs exactly one upstream example and vice versa")
    for path, title in tasks.items():
        if not title.get("zh") or not title.get("en"):
            raise ValueError("task needs both languages: " + path)
    for run_id, record in results.get("official_runs", {}).items():
        if record.get("case") not in by_id:
            raise ValueError("evidence names an unknown case: " + run_id)
    return by_id


def link(lock, path):
    kind = lock["examples"][path]
    return "%s/%s/%s/%s" % (lock["repository"], "tree" if kind == "dir" else "blob",
                            lock["commit"], path)


def device_label(device):
    return {"cpu": "CPU", "cuda": "NVIDIA / CUDA", "rocm": "AMD / ROCm", "ascend": "Ascend"}[device]


def support_page(scope, tasks, results, lock, compat, language):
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
    by_id = {case["id"]: case for case in scope["cases"]}
    by_example = {case.get("example"): case for case in by_id.values()}
    for path in tasks:
        case = by_example[path]
        title = tasks[path][language]
        cells = [words[case["backends"][device]["status"]] for device in DEVICES]
        lines.append("| [%s](%s) | %s |" % (title, link(lock, path), " | ".join(cells)))
    return "\n".join(lines) + "\n"


def validation_page(scope, tasks, results, lock, compat, language):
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
    by_id = {case["id"]: case for case in scope["cases"]}
    for path in tasks:
        case = {case.get("example"): case for case in by_id.values()}[path]
        case_id = case["id"]
        title = tasks[path][language]
        lines += ["", '<a id="%s"></a>' % case_id, "", "## " + title, "",
                  "%s: [`%s`](%s)" % (words["example"], path, link(lock, path))]
        if case.get("entry"):
            lines.append("")
            lines.append("%s: `%s`" % (words["entry"], case["entry"]))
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
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    scope, tasks, results, lock, compat = load()
    check(scope, tasks, results, lock, compat)
    pages = {}
    for language in ("zh", "en"):
        suffix = "" if language == "zh" else ".en"
        pages[ROOT / "docs" / ("support" + suffix + ".md")] = support_page(
            scope, tasks, results, lock, compat, language)
        pages[ROOT / "docs" / ("validation" + suffix + ".md")] = validation_page(
            scope, tasks, results, lock, compat, language)
    failed = False
    for path, text in pages.items():
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                print("stale: " + str(path), file=sys.stderr)
                failed = True
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
