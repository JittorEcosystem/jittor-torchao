"""The task map, the scope model and the examples have to agree."""

import json
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / "support" / name).read_text(encoding="utf-8"))


class TestSupport(unittest.TestCase):
    def test_every_task_is_an_example(self):
        tasks = load("tasks.json")
        for path in tasks:
            self.assertTrue((ROOT / path).is_file(), path)
            self.assertTrue(tasks[path]["zh"] and tasks[path]["en"], path)

    def test_every_example_is_a_task_and_a_case(self):
        scope = load("scope.json")
        tasks = load("tasks.json")
        cases = {case["id"] for case in scope["cases"]}
        stems = {pathlib.PurePosixPath(path).stem for path in tasks}
        self.assertEqual(cases, stems)

    def test_every_case_declares_every_backend(self):
        scope = load("scope.json")
        allowed = {"unverified", "bounded_pass", "blocked", "not_applicable"}
        for case in scope["cases"]:
            self.assertEqual(set(case["backends"]), {"cpu", "cuda", "rocm", "ascend"}, case["id"])
            for device, claim in case["backends"].items():
                self.assertIn(claim["status"], allowed, (case["id"], device))

    def test_examples_parse(self):
        for path in sorted((ROOT / "examples").glob("*.py")):
            compile(path.read_text(encoding="utf-8"), str(path), "exec")

    def test_lock_matches_the_compatibility_pin(self):
        lock = json.loads((ROOT / "upstream" / "lock.json").read_text(encoding="utf-8"))
        compat = json.loads((ROOT / "compatibility.json").read_text(encoding="utf-8"))
        self.assertEqual(lock["commit"], compat["upstream"]["commit"])
        self.assertEqual(lock["version"], compat["upstream"]["version"])


if __name__ == "__main__":
    unittest.main()
