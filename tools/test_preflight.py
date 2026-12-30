"""Tests for preflight.py on throwaway git repositories.  Run:  python test_preflight.py"""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import preflight as pf

GOOD_NB = json.dumps({"cells": [{"cell_type": "code", "source": ["!ls \\\n", "  -la\n", "%cd x\n", "x = 1\n"]}]})
CONST = "MEAN = t([0.4914, 0.4822, 0.4465])\nSTD_DEV = t([0.2023, 0.1994, 0.2010])\n"


class StagedTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)

    def tearDown(self):
        self._tmp.cleanup()

    def stage(self, path, content):
        full = self.root / path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
        subprocess.run(["git", "add", "-f", path], cwd=self.root, check=True, capture_output=True)

    def fails(self):
        return pf.check_files(pf.list_files(True, self.root), True, self.root)[0]

    def assertFails(self, text):
        found = self.fails()
        self.assertTrue(any(text in f for f in found), found)

    def test_good_files_pass(self):
        self.stage("a.py", "x = 1\n")
        self.stage("folder with space/n.ipynb", GOOD_NB)
        self.stage("pkg/__init__.py", "")
        self.stage("README.md", "# Verifiable Federated Unlearning for Backdoor Removal\n")
        self.stage("CrowdGuard/cifar10_crowdguard.py", CONST)
        self.assertEqual(self.fails(), [])

    def test_stray_equals_before_docstring(self):
        self.stage("a.py", '="""Doc."""\nx = 1\n')
        self.assertFails("does not compile")

    def test_empty_file(self):
        self.stage("Unlearning/README.md", "")
        self.assertFails("file is empty")

    def test_index_is_checked_not_the_disk(self):
        self.stage("a.md", "")
        (self.root / "a.md").write_text("fixed on disk only")
        self.assertFails("file is empty")

    def test_forbidden_files(self):
        for path in ("CrowdGuard.zip", "x/run.tar.gz", "x/desktop.ini", "x/__pycache__/a.pyc", "x/wu_runs/a.json",
                     "handoff.pt", "CrowdGuard/warm_ckpnts/warm_seed10.pt"):
            self.stage(path, "data")
        found = "\n".join(self.fails())
        for path in ("CrowdGuard.zip", "run.tar.gz", "desktop.ini", "a.pyc", "wu_runs", "handoff.pt", "warm_ckpnts"):
            self.assertIn(path, found)

    def test_warm_checkpoints_are_allowed(self):
        self.stage("CrowdGuard/warm_ckpts/warm_seed10.pt", "data")
        self.assertEqual(self.fails(), [])

    def test_broken_notebooks(self):
        self.stage("a.ipynb", GOOD_NB[:-3])
        self.assertFails("not a valid notebook")
        self.stage("a.ipynb", GOOD_NB.replace("x = 1", "x = = 1"))
        self.assertFails("cell 0 does not compile")

    def test_swapped_readmes(self):
        self.stage("README.md", "# CrowdGuard\n")
        self.stage("CrowdGuard/README.md", "# Verifiable Federated Unlearning for Backdoor Removal\n")
        found = self.fails()
        self.assertEqual(len(found), 2, found)

    def test_changed_normalization(self):
        self.stage("CrowdGuard/cifar10_crowdguard.py", CONST.replace("0.2023", "0.2470"))
        self.assertFails("STD_DEV")

    def test_files_the_owner_wants_left_alone(self):
        self.stage("CrowdGuard/CrowdGuardClientValidation.py", "x = 1\n")
        self.assertFails("left uncommitted")

    def test_deleting_a_forbidden_file_is_allowed(self):
        self.stage("desktop.ini", "x")
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"], cwd=self.root, check=True)
        subprocess.run(["git", "rm", "-q", "desktop.ini"], cwd=self.root, check=True)
        self.assertEqual(self.fails(), [])


if __name__ == "__main__":
    unittest.main(verbosity=1)
