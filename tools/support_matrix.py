#!/usr/bin/env python3
"""Render the support and validation pages, and import reviewed evidence.

Sources: `support/scope.json` (cases and per-backend status), `support/tasks.json`
(official upstream example per task), `support/upstream-suites.json` (selected
official test suites), `support/results.json` (host runs, suite runs and case
evidence) and `upstream/lock.json` (source pin, example inventory and snapshot
hashes).

`--check` fails when the pages or the snapshot are stale. `--record-suite` imports
one run written by `tools/run_upstream_tests.py`; `--record` imports one run and
binds it to a case.
"""

import argparse
import hashlib
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
DEVICES = ("cpu", "cuda", "rocm", "ascend")
STATUSES = ("unverified", "bounded_pass", "partial", "blocked", "not_applicable")
COLUMNS = ("CPU", "NVIDIA / CUDA", "AMD / ROCm", "Ascend")

LABELS = {
    "zh": {
        "support": "功能与芯片支持",
        "validation": "验证记录",
        "tasks": "项目",
        "unit": "上游单测",
        "device": "设备",
        "result": "结果",
        "scope": "验证范围与限制",
        "unverified": "未验证",
        "bounded_pass": "通过",
        "partial": "部分验证",
        "blocked": "阻塞",
        "not_applicable": "不适用",
        "intro": "先列出上游单测，再列出官方任务。有通过记录的任务排在前面，其次是部分验证的任务。任务名链接到固定提交的上游示例，设备状态链接到验证记录。",
        "baseline": "当前集成固定使用 [%s %s](%s/tree/%s) 和 [Jittor %s](%s/tree/%s)。",
        "legend": "通过指记录中的选定范围已通过。部分验证表示只覆盖了部分范围。阻塞表示当前条件下无法完成验收。未验证表示尚无验收结论。不适用表示该项不在此设备的验收范围内。",
        "testing": "验收与复现方法",
        "selected_nodes": "%d 个选定测试节点",
        "example_run": "官方示例记录",
        "official_run": "选定测试记录",
        "val_intro": "章节顺序与支持表一致。每节列出设备状态、验证范围、运行证据和阻塞原因。",
        "host": "已记录 host：%d 项通过、%d 项跳过（`python tools/run_host_tests.py`）。仅 pin、任务/范围模型、上游快照与打包契约，不是设备验收。",
        "all_unverified": "全部配置未验证",
        "no_config": "尚未登记配置",
        "example": "上游示例",
        "entry": "入口",
        "evidence": "运行记录见 [support/results.json](../support/results.json) 中的 `%s`（`python tools/run_upstream_tests.py` 生成）。",
        "suites": "官方套件",
        "suite_line": "- `%s`：采集 %d、通过 %d、失败 %d、跳过 %d；硬件 %s；commit `%s`",
        "suite_fail": "  失败节点：%s",
        "no_suite": "尚无官方套件记录",
        "runtime_patch": "  运行时：`%s`（固定的 2.0.2 构建加上所列提交的兼容修复）",
        "na_line": "  不适用：%s — %s",
        "platform_skip_line": "  已显式运行平台 skip：%s（官方断言原样执行）",
    },
    "en": {
        "support": "Feature and hardware support",
        "validation": "Validation",
        "tasks": "Item",
        "unit": "Upstream unit tests",
        "device": "Device",
        "result": "Result",
        "scope": "Scope and limitations",
        "unverified": "Unverified",
        "bounded_pass": "Passed",
        "partial": "Partially verified",
        "blocked": "Blocked",
        "not_applicable": "Not applicable",
        "intro": "Upstream unit tests come first, followed by official tasks. Tasks with a passing record appear first, followed by partially verified tasks. Task names link to examples at the pinned upstream commit. Device statuses link to validation details.",
        "baseline": "This integration pins [%s %s](%s/tree/%s) and [Jittor %s](%s/tree/%s).",
        "legend": "Passed applies to the recorded scope. Partially verified indicates incomplete coverage. Blocked means validation could not finish under the current conditions. Unverified means no validation conclusion is recorded. Not applicable means the item is outside the validation scope for that device.",
        "testing": "Acceptance and reproduction",
        "selected_nodes": "%d selected test nodes",
        "example_run": "Official example run",
        "official_run": "Selected test run",
        "val_intro": "Sections follow the order in the support table. Each section records device status, validation scope, run evidence and blockers.",
        "host": "Recorded host: %d passed, %d skipped (`python tools/run_host_tests.py`). Pins, the task/scope model, the upstream snapshot and packaging only; no device acceptance.",
        "all_unverified": "All configurations unverified",
        "no_config": "No configuration registered",
        "example": "Upstream example",
        "entry": "Entry",
        "evidence": "See `%s` in [support/results.json](../support/results.json) (written by `python tools/run_upstream_tests.py`).",
        "suites": "Official suites",
        "suite_line": "- `%s`: %d collected, %d passed, %d failed, %d skipped; hardware %s; commit `%s`",
        "suite_fail": "  failing nodes: %s",
        "no_suite": "No official suite recorded yet",
        "runtime_patch": "  runtime: `%s` (the pinned 2.0.2 build plus the listed compatibility fixes)",
        "na_line": "  not applicable: %s - %s",
        "platform_skip_line": "  platform skip executed: %s (official assertions unchanged)",
    },
}


def load():
    read = lambda name: json.loads((ROOT / name).read_text(encoding="utf-8"))
    return (read("support/scope.json"), read("support/tasks.json"), read("support/results.json"),
            read("upstream/lock.json"), read("compatibility.json"),
            read("support/upstream-suites.json"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def suite_records(results, device):
    return [record for record in results.get("suites", {}).values() if record.get("device") == device]


def suite_ok(record):
    return (not record.get("failed") and not record.get("skipped") and record.get("nodes")
            and all(entry.get("reason") for entry in record.get("not_applicable", [])))


def suite_status(results, device):
    records = suite_records(results, device)
    if not records:
        return "unverified"
    return "bounded_pass" if all(suite_ok(record) for record in records) else "partial"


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
    licence = lock.get("license") or {}
    if licence:
        path = snapshot / licence["path"]
        if not path.is_file() or digest(path) != licence["sha256"]:
            raise ValueError("snapshot licence differs from the lock")
    for name, paths in suites.get("suites", {}).items():
        if not paths:
            raise ValueError("empty official suite: " + name)
        for rel in paths:
            if not (snapshot / rel.split("::", 1)[0]).is_file():
                raise ValueError("suite " + name + " names a file outside the snapshot: " + rel)
    for run_id, record in results.get("suites", {}).items():
        if record.get("device") not in DEVICES:
            raise ValueError("suite record has an invalid device: " + run_id)
        if record.get("upstream_commit") != lock["commit"]:
            raise ValueError("suite record used a different upstream commit: " + run_id)
        if not record.get("hardware"):
            raise ValueError("suite record has no hardware identity: " + run_id)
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
            if claim["status"] in ("bounded_pass", "partial", "blocked") and not claim.get("scope"):
                raise ValueError("case " + case["id"] + "/" + device + " needs a recorded scope")
            if claim["status"] == "bounded_pass":
                run_id = claim.get("run_id")
                record = (results.get("official_runs", {}).get(run_id)
                          or results.get("example_runs", {}).get(run_id))
                if not record or record.get("exit_code") != 0:
                    raise ValueError("bounded_pass needs a successful evidence record: " + case["id"] + "/" + device)
    if set(tasks) != {case.get("example") for case in by_id.values()}:
        raise ValueError("every case needs exactly one upstream example and vice versa")
    for path, title in tasks.items():
        if not title.get("zh") or not title.get("en"):
            raise ValueError("task needs both languages: " + path)
    return by_id


def record_suite(path, device, hardware, results, lock):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("backend") != "jittor" or data.get("device") != device:
        raise ValueError("evidence backend/device differs from the claim")
    if data.get("upstream_commit") != lock["commit"]:
        raise ValueError("evidence used a different upstream commit")
    if hardware and hardware != data.get("hardware"):
        raise ValueError("--hardware must equal the measured identity")
    if not data.get("hardware"):
        raise ValueError("evidence records no hardware identity")
    if not data.get("nodes"):
        raise ValueError("evidence has no executed nodes")
    results.setdefault("suites", {})[str(data.get("suite")) + ":" + device] = data
    return True


def record_case(path, case_id, device, hardware, scope, results, lock):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("backend") != "jittor" or data.get("device") != device:
        raise ValueError("evidence backend/device differs from the claim")
    if data.get("exit_code") != 0 or data.get("failed") or data.get("skipped"):
        raise ValueError("evidence has failures or skips; it cannot grant acceptance")
    if not data.get("nodes"):
        raise ValueError("evidence has no executed nodes")
    if data.get("upstream_commit") != lock["commit"]:
        raise ValueError("evidence used a different upstream commit")
    measured = data.get("hardware") or ""
    if hardware and hardware != measured:
        raise ValueError("--hardware must equal the measured identity")
    if not measured:
        raise ValueError("evidence records no hardware identity")
    run_id = case_id + ":" + device
    results.setdefault("official_runs", {})[run_id] = data
    case = next(c for c in scope["cases"] if c["id"] == case_id)
    if case["backends"][device]["status"] not in ("unverified", "partial"):
        raise ValueError("cannot upgrade a claim with status " + case["backends"][device]["status"])
    case["backends"][device] = {"status": "bounded_pass", "run_id": run_id, "hardware": measured,
                                "scope": "official suite " + ",".join(sorted(data.get("suites", {})) or [data.get("suite", "")])}
    return True


def record_example(path, case_id, device, hardware, scope, results, lock, compat):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("kind") != "example" or data.get("device") != device:
        raise ValueError("example evidence device differs from the claim")
    if data.get("exit_code") != 0:
        raise ValueError("example evidence did not complete successfully")
    if data.get("upstream_commit") and data["upstream_commit"] != lock["commit"]:
        raise ValueError("example evidence used a different upstream commit")
    if data.get("framework_commit") != compat["framework_source"]["commit"]:
        raise ValueError("example evidence used a different framework commit")
    measured = data.get("hardware") or ""
    if hardware and hardware != measured:
        raise ValueError("--hardware must equal the measured identity")
    if not measured:
        raise ValueError("example evidence records no hardware identity")
    case = next(c for c in scope["cases"] if c["id"] == case_id)
    if data.get("upstream_path") and data["upstream_path"] != case.get("example"):
        raise ValueError("example evidence belongs to another upstream path")
    run_id = "example:" + case_id + ":" + device
    results.setdefault("example_runs", {})[run_id] = data
    if case["backends"][device]["status"] not in ("unverified", "partial"):
        raise ValueError("cannot upgrade a claim with status " + case["backends"][device]["status"])
    case["backends"][device] = {"status": "bounded_pass", "run_id": run_id, "hardware": measured,
                                "scope": data.get("scope") or "official example executed"}
    return True


def link(lock, path):
    kind = lock["examples"][path]
    return "%s/%s/%s/%s" % (lock["repository"], "tree" if kind == "dir" else "blob",
                            lock["commit"], path)


def device_label(device):
    return {"cpu": "CPU", "cuda": "NVIDIA / CUDA", "rocm": "AMD / ROCm", "ascend": "Ascend"}[device]


def ordered_cases(scope, tasks):
    by_example = {case["example"]: case for case in scope["cases"]}

    def priority(path):
        statuses = {claim["status"] for claim in by_example[path]["backends"].values()}
        if "bounded_pass" in statuses:
            return 0
        if "partial" in statuses:
            return 1
        return 2

    return [by_example[path] for path in sorted(tasks, key=priority)]


def support_page(scope, tasks, results, lock, compat, suites, language):
    words = LABELS[language]
    suffix = "" if language == "zh" else ".en"
    validation = "validation" + suffix + ".md"
    testing = "testing" + suffix + ".md"
    upstream = compat["upstream"]
    framework = compat["framework_source"]
    baseline = words["baseline"] % (upstream["package"], upstream["version"], upstream["repository"],
                                     upstream["commit"], framework["version"], framework["repository"],
                                     framework["commit"])
    lines = ["# " + words["support"], "", "[中文](support.md) · [English](support.en.md)", "",
             words["intro"], "", baseline, "",
             "[%s](%s) · [%s](%s)" % (words["validation"], validation, words["testing"], testing), "",
             "| " + words["tasks"] + " | " + " | ".join(COLUMNS) + " |",
             "| --- | --- | --- | --- | --- |"]

    cells = []
    for device in DEVICES:
        state = words[suite_status(results, device)]
        cell = "[%s](%s#unit-tests)" % (state, validation)
        nodes = {node for record in suite_records(results, device) for node in record.get("nodes", [])}
        if nodes:
            cell += "<br>" + words["selected_nodes"] % len(nodes)
        cells.append(cell)
    lines.append("| [%s](%s) | %s |" % (words["unit"], testing, " | ".join(cells)))

    for case in ordered_cases(scope, tasks):
        path = case["example"]
        title = tasks[path][language]
        cells = []
        for device in DEVICES:
            claim = case["backends"][device]
            cell = "[%s](%s#%s)" % (words[claim["status"]], validation, case["id"])
            run_id = claim.get("run_id")
            if run_id in results.get("example_runs", {}):
                cell += "<br>" + words["example_run"]
            elif run_id in results.get("official_runs", {}):
                cell += "<br>" + words["official_run"]
            cells.append(cell)
        lines.append("| [%s](%s) | %s |" % (title, link(lock, path), " | ".join(cells)))
    lines += ["", words["legend"]]
    return "\n".join(lines) + "\n"


def validation_page(scope, tasks, results, lock, compat, suites, language):
    words = LABELS[language]
    host = results.get("host", {})
    suffix = "" if language == "zh" else ".en"
    support = "support" + suffix + ".md"
    testing = "testing" + suffix + ".md"
    lines = ["# " + words["validation"], "", "[中文](validation.md) · [English](validation.en.md)", "",
             words["val_intro"], "",
             "[%s](%s) · [%s](%s)" % (words["support"], support, words["testing"], testing), "",
             '<a id="unit-tests"></a>', "", "## " + words["unit"], "",
             words["host"] % (host.get("passed", 0), host.get("skipped", 0)), "",
             "| " + words["device"] + " | " + words["result"] + " |", "| --- | --- |"]
    for device in DEVICES:
        lines.append("| %s | %s |" % (device_label(device), words[suite_status(results, device)]))
    for device in DEVICES:
        records = suite_records(results, device)
        if not records:
            continue
        lines += ["", "**" + words["suites"] + " / " + device_label(device) + "**", ""]
        for record in records:
            if record.get("framework_commit") and record["framework_commit"] != compat["framework_source"]["commit"]:
                raise ValueError("suite record used a different framework commit")
            lines.append(words["suite_line"] % (record.get("suite"), record.get("collected", 0),
                                                record.get("passed", 0), record.get("failed", 0),
                                                record.get("skipped", 0),
                                                "%s%s" % (record.get("hardware"), " (" + str(record["hardware_source"]) + ")" if record.get("hardware_source") else ""),
                                                record.get("upstream_commit", "")[:12]))
            if record.get("runtime_patch"):
                lines.append(words["runtime_patch"] % record["runtime_patch"])
            if record.get("platform_skip_override"):
                lines.append(words["platform_skip_line"] % "; ".join(record["platform_skip_override"]))
            for entry in record.get("not_applicable", []):
                reason = entry.get("reason")
                if isinstance(reason, dict):
                    reason = reason.get(language, reason.get("en"))
                lines.append(words["na_line"] % (entry.get("node"), reason))
            if record.get("failed") or record.get("errors"):
                lines.append(words["suite_fail"] % (", ".join(record.get("failed_nodes", [])[:5]) or "-"))
    for case in ordered_cases(scope, tasks):
        path = case["example"]
        title = tasks[path][language]
        lines += ["", '<a id="%s"></a>' % case["id"], "", "## " + title, "",
                  "%s: [`%s`](%s)" % (words["example"], path, link(lock, path))]
        if case.get("entry"):
            lines += ["", "%s: `%s`" % (words["entry"], case["entry"])]
        lines += ["",
                  "| " + words["device"] + " | " + words["result"] + " | " + words["scope"] + " |",
                  "| --- | --- | --- |"]
        evidence_ids = []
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
                evidence_ids.append(claim["run_id"])
        for run_id in evidence_ids:
            lines += ["", words["evidence"] % run_id]
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--record-suite", type=pathlib.Path, help="import one completed suite run")
    parser.add_argument("--record", type=pathlib.Path, help="import one completed run for a case")
    parser.add_argument("--record-example", type=pathlib.Path, help="import one completed official example run")
    parser.add_argument("--case")
    parser.add_argument("--device", choices=DEVICES)
    parser.add_argument("--hardware")
    args = parser.parse_args(argv)
    scope, tasks, results, lock, compat, suites = load()
    changed = False
    if args.record_suite:
        if not args.device:
            parser.error("--record-suite needs --device")
        changed = record_suite(args.record_suite, args.device, args.hardware, results, lock)
    if args.record:
        if not (args.case and args.device):
            parser.error("--record needs --case and --device")
        changed = record_case(args.record, args.case, args.device, args.hardware, scope, results, lock) or changed
    if args.record_example:
        if not (args.case and args.device):
            parser.error("--record-example needs --case and --device")
        changed = record_example(args.record_example, args.case, args.device, args.hardware,
                                 scope, results, lock, compat) or changed
    if changed:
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
