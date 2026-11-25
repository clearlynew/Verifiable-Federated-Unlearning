"""Tests for the warm-start path: pretrain_central.py output format, normalisation
constants shared with the runner, and cifar10_crowdguard.load_init_checkpoint.

Needs torch + openfl (it imports cifar10_crowdguard); no CIFAR-10 data.
Run:  python test_warm_start.py
"""

import hashlib
import os
import re
import tempfile
import unittest

import torch

import cifar10_crowdguard as cg
from lightweight_resnet18 import LightweightResNet18


class NormalisationTests(unittest.TestCase):
    def test_pretrain_constants_match_the_runner(self):
        # pretrain_central.py is a script (it parses args in main()), so read its
        # constants from the source instead of importing it
        src = open(os.path.join(os.path.dirname(__file__), "pretrain_central.py")).read()
        mean = tuple(float(x) for x in re.search(r"^MEAN = \((.*?)\)", src, re.M).group(1).split(","))
        std = tuple(float(x) for x in re.search(r"^STD = \((.*?)\)", src, re.M).group(1).split(","))
        self.assertEqual(mean, tuple(round(float(x), 4) for x in cg.MEAN))
        self.assertEqual(std, tuple(round(float(x), 4) for x in cg.STD_DEV))


class LoadInitCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        torch.manual_seed(0)
        self.model = LightweightResNet18()
        self.state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def tearDown(self):
        self.dir.cleanup()

    def save(self, obj, name="warm.pt"):
        path = os.path.join(self.dir.name, name)
        torch.save(obj, path)
        return path

    def test_wrapped_checkpoint_loads_exactly_with_meta_and_hash(self):
        path = self.save({"state_dict": self.state,
                          "meta": {"seed": 10, "epochs": 40, "final_test_acc_info_only": 0.88}})
        state, meta, sha = cg.load_init_checkpoint(path)
        self.assertEqual(meta["epochs"], 40)
        self.assertEqual(sha, hashlib.sha256(open(path, "rb").read()).hexdigest())
        fresh = LightweightResNet18()
        fresh.load_state_dict(state, strict=True)
        for k, v in self.state.items():
            self.assertTrue(torch.equal(fresh.state_dict()[k].cpu(), v), k)

    def test_bare_state_dict_is_accepted(self):
        state, meta, _ = cg.load_init_checkpoint(self.save(self.state))
        self.assertEqual(meta, {})
        LightweightResNet18().load_state_dict(state, strict=True)

    def test_wrong_architecture_is_rejected_by_strict_load(self):
        bad = dict(self.state)
        bad.pop(next(iter(bad)))
        state, _, _ = cg.load_init_checkpoint(self.save({"state_dict": bad}))
        with self.assertRaises(RuntimeError):
            LightweightResNet18().load_state_dict(state, strict=True)

    def test_hash_changes_with_the_file(self):
        a = cg.load_init_checkpoint(self.save({"state_dict": self.state}, "a.pt"))[2]
        other = {k: v + 1 if torch.is_floating_point(v) else v for k, v in self.state.items()}
        b = cg.load_init_checkpoint(self.save({"state_dict": other}, "b.pt"))[2]
        self.assertNotEqual(a, b)


class ArgumentTests(unittest.TestCase):
    def parse(self, *argv):
        import sys
        old = sys.argv
        sys.argv = ["cifar10_crowdguard.py", *argv]
        try:
            return cg.parse_args()
        finally:
            sys.argv = old

    def test_defaults_are_the_original_behaviour(self):
        a = self.parse()
        self.assertEqual((a.init_checkpoint, a.aggregation_mode, a.filter_start_round),
                         (None, "detection_only", 0))

    def test_new_flags_parse(self):
        a = self.parse("--init_checkpoint", "w.pt", "--aggregation_mode", "hybrid_filter",
                       "--filter_start_round", "3")
        self.assertEqual((a.init_checkpoint, a.aggregation_mode, a.filter_start_round),
                         ("w.pt", "hybrid_filter", 3))

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(SystemExit):
            self.parse("--aggregation_mode", "median")


if __name__ == "__main__":
    unittest.main(verbosity=2)
