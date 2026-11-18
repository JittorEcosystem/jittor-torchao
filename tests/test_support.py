"""The task map, the scope model and the upstream snapshot have to agree."""

import hashlib
import json
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


class TestSupport(unittest.TestCase):
    def test_every_task_is_an_upstream_example(self):
        tasks = load("support/tasks.json")
        lock = load("upstream/lock.json")
        self.assertEqual(set(tasks), set(lock["examples"]))
        for path, title in tasks.items():
            self.assertIn(lock["examples"][path], ("dir", "file"), path)
            self.assertTrue(title["zh"] and title["en"], path)

    def test_every_case_matches_a_task(self):
        scope = load("support/scope.json")
        tasks = load("support/tasks.json")
        keys = {case.get("example") for case in scope["cases"]}
        self.assertEqual(keys, set(tasks))

    def test_every_case_declares_every_backend(self):
        scope = load("support/scope.json")
        allowed = {"unverified", "bounded_pass", "blocked", "not_applicable"}
        for case in scope["cases"]:
            self.assertEqual(set(case["backends"]), {"cpu", "cuda", "rocm", "ascend"}, case["id"])
            for device, claim in case["backends"].items():
                self.assertIn(claim["status"], allowed, (case["id"], device))

    def test_upstream_snapshot_matches_the_lock(self):
        lock = load("upstream/lock.json")
        root = ROOT / lock.get("snapshot_root", "upstream/snapshot")
        self.assertTrue(lock["files"], "the snapshot records no files")
        for rel, expected in lock["files"].items():
            path = root / rel
            self.assertTrue(path.is_file(), rel)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected, rel)
        licence = lock.get("license") or {}
        if licence:
            path = root / licence["path"]
            self.assertTrue(path.is_file(), licence["path"])

    def test_official_suites_name_snapshot_files(self):
        lock = load("upstream/lock.json")
        root = ROOT / lock.get("snapshot_root", "upstream/snapshot")
        suites = load("support/upstream-suites.json")["suites"]
        self.assertTrue(suites, "no official suite is selected")
        for name, paths in suites.items():
            self.assertTrue(paths, name)
            for rel in paths:
                self.assertTrue((root / rel.split("::", 1)[0]).is_file(), (name, rel))

    def test_lock_matches_the_compatibility_pin(self):
        lock = load("upstream/lock.json")
        compat = load("compatibility.json")
        self.assertEqual(lock["commit"], compat["upstream"]["commit"])
        self.assertEqual(lock["version"], compat["upstream"]["version"])


if __name__ == "__main__":
    unittest.main()
