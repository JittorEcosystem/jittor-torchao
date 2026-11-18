"""The pin lives twice; the two copies have to agree."""

import unittest

import jittor_torchao as pkg


class TestPins(unittest.TestCase):
    def test_compatibility_json_matches_the_constants(self):
        data = pkg.compatibility()
        self.assertEqual(data["package"], "jittor-torchao")
        self.assertEqual(data["module"], "jittor_torchao")
        self.assertEqual(data["framework_source"]["commit"], pkg.pins.FRAMEWORK_COMMIT)
        self.assertEqual(data["framework_source"]["version"], pkg.pins.FRAMEWORK_VERSION)
        self.assertEqual(data["upstream"]["package"], pkg.pins.UPSTREAM_PACKAGE)
        self.assertEqual(data["upstream"]["version"], pkg.pins.UPSTREAM_VERSION)
        self.assertEqual(data["upstream"]["commit"], pkg.pins.UPSTREAM_COMMIT)

    def test_commits_are_full_shas(self):
        for commit in (pkg.pins.FRAMEWORK_COMMIT, pkg.pins.UPSTREAM_COMMIT):
            self.assertRegex(commit, r"^[0-9a-f]{40}$")

    def test_describe_versions_names_each_checkout(self):
        text = pkg.describe_versions()
        self.assertEqual(text["upstream_commit"], pkg.pins.UPSTREAM_COMMIT)
        self.assertEqual(text["framework_commit"], pkg.pins.FRAMEWORK_COMMIT)


if __name__ == "__main__":
    unittest.main()
