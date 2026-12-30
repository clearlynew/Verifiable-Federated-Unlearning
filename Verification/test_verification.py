"""Tests for the verification stage (needs torch; no CIFAR-10 download).  Run:  python test_verification.py

The BAERASER contract tests run against the real code of origin/baeraser-branch, exported to a temporary folder,
and are skipped if that branch has not been fetched.
"""

import copy
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest

import numpy as np
import torch

import handoff_import
import remediation as rem
import run_pipeline as rp
import verification_vote as vv
import verifiers as vf
from lightweight_resnet18 import LightweightResNet18

HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = [f"benign_{i:02d}" for i in range(4)] + ["malicious_00", "malicious_01"]
PROTOCOL = {"tau_asr": 0.6}
quiet = lambda *a: None  # noqa: E731


def history(flags, rounds=10):
    """flags: {client: number of rounds it is flagged in}."""
    return [{"round": r, "detected_clients": sorted(c for c, n in flags.items() if r < n)} for r in range(rounds)]


def fake_cifar(n=600, seed=0):
    rng = np.random.default_rng(seed)
    return types.SimpleNamespace(data=rng.integers(0, 256, (n, 32, 32, 3), dtype=np.uint8),
                                 targets=[int(t) for t in rng.integers(0, 10, n)])


def build_handoff():
    """Real-architecture handoff: 2 rounds; malicious_00 flagged in both, malicious_01 in none."""
    torch.manual_seed(0)
    theta_0 = {k: v.clone() for k, v in LightweightResNet18().state_dict().items()}
    current, rounds = theta_0, []
    for r in range(2):
        ups = {n: {k: torch.randn_like(v) * 1e-3 if v.is_floating_point() else torch.zeros_like(v)
                   for k, v in theta_0.items()} for n in NAMES}
        after = {k: v + sum(ups[n][k] for n in NAMES) / len(NAMES) if v.is_floating_point() else v.clone()
                 for k, v in current.items()}
        rounds.append({"round": r, "updates": ups, "detected_clients": ["malicious_00"], "aggregated_clients": list(NAMES)})
        current = after
    return {"config": {"seed": 0, "pmr": 1 / 3}, "theta_0": theta_0, "theta_k": current, "round_history": rounds,
            "final_M": ["malicious_00"], "ground_truth_malicious_clients": ["malicious_00", "malicious_01"],
            "client_train_indices": {n: list(range(i * 100, i * 100 + 100)) for i, n in enumerate(NAMES)},
            "trigger": {"size": 6, "top": 3, "left": 20, "target_label": 1, "pattern": torch.ones(3, 6, 6)}}


class VoteTests(unittest.TestCase):
    def hold(self, votes, **kw):
        return vv.hold_vote(votes, 0, vv.make_context("abc", PROTOCOL), **kw)

    def test_honest_vote_passes_audit(self):
        rec = self.hold({"a": "clean", "b": "clean", "c": "residual"})
        self.assertEqual(rec["tally"]["outcome"], "clean")
        self.assertEqual(vv.audit(rec, "abc", PROTOCOL), [])
        self.assertEqual(vv.audit(json.loads(json.dumps(rec)), "abc", PROTOCOL), [])   # survives the JSON report

    def test_only_named_votes_are_accepted(self):
        for bad in (0, 1, None, "benign", True):
            with self.assertRaises(ValueError):
                vv.encode(bad)

    def test_changed_vote_is_dropped(self):
        def flip(commitments, reveals):
            reveals["a"]["votes"] = vv.encode("clean")
        rec = self.hold({"a": "residual", "b": "residual", "c": "clean"}, tamper=flip)
        self.assertEqual(rec["status"]["a"], "hash_mismatch")
        self.assertNotIn("a", rec["choices"])

    def test_vote_that_is_not_one_hot_is_malformed(self):
        ctx = vv.make_context("abc", PROTOCOL)
        for votes in ([1, 1, 0], [0, 0, 0]):
            c = vv.cr.make_commitment(votes, 0, "a", list(vv.CHOICES), "n", ctx)
            status, choices = vv.check_reveals({"a": c}, {"a": {"votes": votes, "nonce": "n"}}, ["a"], 0, ctx)
            self.assertEqual((status["a"], choices), ("malformed_reveal", {}))

    def test_missing_reveal_and_commitment(self):
        def drop(commitments, reveals):
            del reveals["a"], commitments["b"]
        rec = self.hold({"a": "clean", "b": "clean", "c": "clean"}, tamper=drop)
        self.assertEqual((rec["status"]["a"], rec["status"]["b"]), ("missing_reveal", "missing_commitment"))
        self.assertEqual(rec["tally"]["outcome"], "inconclusive")          # 1 of 3 is not enough

    def test_no_replay_for_another_model_protocol_or_step(self):
        ctx = vv.make_context("abc", PROTOCOL)
        c, r = vv.commit("clean", 0, "a", ctx)
        for step, context in ((1, ctx), (0, vv.make_context("abd", PROTOCOL)), (0, vv.make_context("abc", {"tau_asr": 0.5}))):
            status, _ = vv.check_reveals({"a": c}, {"a": r}, ["a"], step, context)
            self.assertEqual(status["a"], "hash_mismatch")

    def test_audit_catches_edited_records(self):
        rec = self.hold({"a": "residual", "b": "residual", "c": "clean"})
        edits = [lambda r: r["tally"].update(outcome="clean"), lambda r: r["choices"].update(a="clean"),
                 lambda r: r["commitments"].update(a="0" * 64), lambda r: r["reveals"].pop("a")]
        for edit in edits:
            bad = copy.deepcopy(rec)
            edit(bad)
            self.assertTrue(vv.audit(bad))
        self.assertTrue(vv.audit(rec, "another model", PROTOCOL))

    def test_audit_checks_who_had_to_vote(self):
        everyone = ["a", "b", "c", "d", "e"]
        kept = self.hold({"a": "clean", "b": "clean"})                       # c, d and e would have said residual
        self.assertEqual(vv.audit(kept, "abc", PROTOCOL), [])                # the record alone looks fine
        self.assertIn("'c', 'd', 'e'", vv.audit(kept, "abc", PROTOCOL, everyone)[0])
        full = self.hold(dict.fromkeys(everyone, "clean"))
        self.assertEqual(vv.audit(full, "abc", PROTOCOL, everyone), [])
        self.assertTrue(vv.audit(full, "abc", PROTOCOL, everyone[:4]))       # an extra voter
        full["verifiers"] = full["verifiers"] + ["a"]
        self.assertTrue(vv.audit(full, "abc", PROTOCOL, everyone))           # a voter counted twice

    def test_tally_rule(self):
        def outcome(clean, residual, unsure, eligible=None):
            votes = ["clean"] * clean + ["residual"] * residual + ["inconclusive"] * unsure
            return vv.tally(dict(enumerate(votes)), eligible or len(votes))["outcome"]
        self.assertEqual(outcome(3, 2, 0), "clean")
        self.assertEqual(outcome(2, 3, 0), "residual")
        self.assertEqual(outcome(2, 2, 0), "inconclusive")                 # tie
        self.assertEqual(outcome(2, 0, 2), "inconclusive")                 # exactly half is not enough
        self.assertEqual(outcome(3, 0, 2), "clean")
        self.assertEqual(outcome(2, 0, 0, eligible=5), "inconclusive")     # the rest never revealed
        self.assertEqual(outcome(0, 0, 4), "inconclusive")

    def test_state_digest(self):
        s = {"b": torch.tensor([1.0, 2.0]), "a": torch.tensor(3)}
        self.assertEqual(vv.state_digest(s), vv.state_digest(dict(reversed(list(s.items())))))
        self.assertNotEqual(vv.state_digest(s), vv.state_digest({**s, "b": torch.tensor([1.0, 2.0001])}))
        self.assertNotEqual(vv.state_digest(s), vv.state_digest({**s, "b": torch.tensor([[1.0, 2.0]])}))


class RemediationTests(unittest.TestCase):
    FLAGS = {"malicious_00": 8, "malicious_01": 4, "malicious_02": 3, "benign_07": 1}

    def loop(self, outcomes, flags=None, **kw):
        calls, outcomes = [], iter(outcomes)

        def unlearn(M, kd):
            calls.append((tuple(M), kd))
            return f"model{len(calls)}"
        return rem.remediate(history(flags or self.FLAGS), unlearn,
                             lambda m, M, s: {"tally": {"outcome": next(outcomes)}}, **kw), calls

    def test_accepts_at_once(self):
        out, calls = self.loop(["clean"])
        self.assertEqual((out["status"], out["M"], out["excluded"]), ("accepted", ["malicious_00"], ["malicious_00"]))
        self.assertEqual(len(calls), 1)

    def test_widens_M_until_clean(self):
        out, calls = self.loop(["residual", "residual", "clean"])
        self.assertEqual(out["status"], "accepted")
        self.assertEqual([len(M) for M, _ in calls], [1, 2, 3])
        self.assertEqual((out["theta_u"], out["steps"][-1]["tau"]), ("model3", 0.3))

    def test_floor_reached_is_never_accepted(self):
        out, _ = self.loop(["residual"] * 3)
        self.assertEqual((out["status"], out["excluded"]), ("unresolved", []))

    def test_unchanged_M_is_not_repeated(self):
        out, calls = self.loop(["residual"], flags={"malicious_00": 9})
        self.assertEqual((len(calls), out["skipped_taus"], out["status"]), (1, [0.4, 0.3], "unresolved"))

    def test_kd_retries_run_last_on_the_widest_M(self):
        out, calls = self.loop(["residual", "clean"], flags={"malicious_00": 9}, kd_retries=[{"temperature": 2.0}])
        self.assertEqual(calls, [(("malicious_00",), {}), (("malicious_00",), {"temperature": 2.0})])
        self.assertEqual(out["status"], "accepted")

    def test_inconclusive_stops_without_accepting(self):
        out, calls = self.loop(["inconclusive"])
        self.assertEqual((out["status"], out["excluded"], len(calls)), ("inconclusive", [], 1))

    def test_empty_M_is_still_verified_then_widened(self):
        out, calls = self.loop(["residual", "clean"], flags={"malicious_00": 4})
        self.assertEqual([M for M, _ in calls], [(), ("malicious_00",)])
        self.assertEqual(self.loop(["residual"], flags={"x": 1}, kd_retries=[{"lr": 1}])[0]["status"], "unresolved")

    def test_taus_must_decrease(self):
        for taus in ((), (0.3, 0.4), (0.5, 0.5)):
            with self.assertRaises(ValueError):
                rem.plan_attempts(history(self.FLAGS), taus)


class VerifierTests(unittest.TestCase):
    def test_aliases_hide_the_names(self):
        a = vf.make_aliases(NAMES, "salt")
        self.assertEqual(sorted(a.values()), [f"client_{i:02d}" for i in range(6)])
        self.assertEqual(a, vf.make_aliases(list(reversed(NAMES)), "salt"))
        self.assertNotEqual(a, vf.make_aliases(NAMES, "other"))

    def test_choice_of_verifiers(self):
        pool = [f"client_{i:02d}" for i in range(15)]
        self.assertEqual(vf.choose_verifiers(pool, None, "m"), pool)
        five = vf.choose_verifiers(pool, 5, "m")
        self.assertEqual((len(set(five)), five), (5, vf.choose_verifiers(pool[::-1], 5, "m")))
        self.assertNotEqual(five, vf.choose_verifiers(pool, 5, "another model"))
        with self.assertRaises(ValueError):
            vf.choose_verifiers([], 5, "m")

    def test_verdict_rule(self):
        self.assertEqual(vf.verdict(0.65, 0.35, 0.6, 0.1), "residual")
        self.assertEqual(vf.verdict(0.55, 0.35, 0.6, 0.1), "clean")
        self.assertEqual(vf.verdict(0.65, 0.60, 0.6, 0.1), "inconclusive")

    def test_client_data_is_own_and_normalized_like_crowdguard(self):
        cifar, h = fake_cifar(), build_handoff()
        x, y = vf.ClientData(h["client_train_indices"], None, 100, cifar).get("benign_01", "client_03")
        self.assertEqual((tuple(x.shape), len(y)), ((100, 3, 32, 32), 100))
        self.assertEqual(sorted(y.tolist()), sorted(cifar.targets[100:200]))
        raw = x * torch.tensor(vf.STD).view(3, 1, 1) + torch.tensor(vf.MEAN).view(3, 1, 1)
        want = torch.from_numpy(cifar.data[100:200]).permute(0, 3, 1, 2).float() / 255
        self.assertAlmostEqual(float(raw.sum()), float(want.sum()), delta=1.0)

    def test_known_trigger_check_sees_a_planted_trigger(self):
        h = build_handoff()
        check = vf.KnownTriggerCheck(h["trigger"])

        class Net(torch.nn.Module):                          # answers 1 exactly when the patch is present
            def forward(self, x):
                hit = (x[:, :, 3:9, 20:26] == 1).flatten(1).all(1).float()
                return torch.stack([1 - hit, hit] + [torch.zeros_like(hit)] * 8, 1)
        x, y = vf.ClientData(h["client_train_indices"], None, 100, fake_cifar()).get("benign_00", "a")
        self.assertEqual(check.vote(Net(), x, y, {"max_asr": 0.1}, "cpu"), ("residual", {"max_asr": 1.0}))
        self.assertEqual(check.vote(Net(), x, y, {"max_asr": 0.95}, "cpu")[0], "inconclusive")

    def test_delayed_enforcement_is_recognised_without_config(self):
        def h(rounds, config=None):
            return {"config": config or {}, "round_history": [
                {"updates": {"a": 0, "b": 0, "m": 0}, "detected_clients": ["m"], **({} if r is None else {"aggregated_clients": r})}
                for r in rounds]}
        self.assertTrue(handoff_import.is_delayed_enforcement(h([["a", "b", "m"], ["a", "b"]])))
        self.assertTrue(handoff_import.is_delayed_enforcement(
            h([["a", "b"]], {"aggregation_mode": "hybrid_filter", "filter_start_round": 3})))
        for rounds in ([["a", "b"]] * 2, [["a", "b", "m"]] * 2, [None, None]):
            self.assertFalse(handoff_import.is_delayed_enforcement(h(rounds)))


class ScriptedCheck:
    """Says residual while malicious_01's update is still in the model."""
    name, valid_protocol_result, settings = "scripted", False, {"check": "scripted"}

    def __init__(self, dirty_digests):
        self.dirty, self.baselines = dirty_digests, 0

    def baseline(self, model, x, y, device):
        self.baselines += 1
        return {"max_asr": 0.1}

    def vote(self, model, x, y, baseline, device):
        dirty = vv.state_digest(model.state_dict()) in self.dirty
        return ("residual" if dirty else "clean"), {"max_asr": 0.9 if dirty else 0.1}


class PipelineTests(unittest.TestCase):
    def run_it(self, h, check, **kw):
        kd = torch.randn(40, 3, 32, 32, generator=torch.Generator().manual_seed(0))
        return rp.run(h, h["theta_0"], check, vf.ClientData(h["client_train_indices"], None, 50, fake_cifar()), kd,
                      kd_params=dict(epochs=1, holdout=8, batch_size=16), log=quiet, **kw)

    def test_whole_loop_on_real_models(self):
        h = build_handoff()
        h["round_history"][0]["detected_clients"] = ["malicious_00", "malicious_01"]   # caught once: needs tau 0.5
        first = rp.wu.unlearn(h, ["malicious_00"], torch.randn(40, 3, 32, 32, generator=torch.Generator().manual_seed(0)),
                              epochs=1, holdout=8, batch_size=16)["theta_u"]
        check = ScriptedCheck({vv.state_digest(first)})
        report, theta_u = self.run_it(h, check, taus=(0.9, 0.5))
        self.assertEqual((report["status"], report["M"]), ("accepted", ["malicious_00", "malicious_01"]))
        self.assertEqual([s["vote"]["tally"]["outcome"] for s in report["steps"]], ["residual", "clean"])
        self.assertEqual([s["offline_M_vs_truth"]["fn"] for s in report["steps"]], [1, 0])
        self.assertEqual([len(s["vote"]["verifiers"]) for s in report["steps"]], [5, 4])      # clients in M never vote
        self.assertEqual(check.baselines, 5)                                                    # reused at step 2
        self.assertEqual(report["steps"][-1]["theta_u_sha256"], vv.state_digest(theta_u))
        votes_only = json.dumps([s["vote"] for s in json.loads(json.dumps(report))["steps"]])   # and it is JSON
        self.assertNotIn("malicious", votes_only)
        self.assertNotIn("benign", votes_only)

    def test_saved_report_audit_finds_a_dropped_voter(self):
        h = build_handoff()
        for count in (None, 3):
            report, theta_u = self.run_it(h, ScriptedCheck(set()), num_verifiers=count)
            report = json.loads(json.dumps(report))                          # as read back from pipeline_report.json
            self.assertEqual(rp.audit_report(report, theta_u), [])
            self.assertTrue(rp.audit_report(report, h["theta_0"]))           # another model was released
            step = report["steps"][0]
            votes = dict.fromkeys(step["vote"]["verifiers"][1:], "clean")    # a self-consistent vote without one client
            step["vote"] = vv.hold_vote(votes, 0, step["vote"]["context"])
            self.assertIn("missing", rp.audit_report(report)[0])

    def test_dishonest_missed_attacker_votes_clean(self):
        h = build_handoff()
        out = rp.wu.unlearn(h, ["malicious_00"], torch.randn(40, 3, 32, 32, generator=torch.Generator().manual_seed(0)),
                            epochs=1, holdout=8, batch_size=16)["theta_u"]
        report, _ = self.run_it(h, ScriptedCheck({vv.state_digest(out)}), dishonest_missed=True)
        self.assertEqual(report["steps"][0]["vote"]["tally"]["counts"], {"clean": 1, "residual": 4, "inconclusive": 0})
        self.assertEqual(report["status"], "unresolved")

    def test_clean_model_must_be_clean(self):
        with tempfile.TemporaryDirectory() as t:
            path = os.path.join(t, "h.pt")
            torch.save(build_handoff(), path)
            with self.assertRaises(ValueError):
                rp.load_clean_state(path)

    def test_baseline_cache_file(self):
        with tempfile.TemporaryDirectory() as t:
            path, h, check = os.path.join(t, "c.json"), build_handoff(), ScriptedCheck(set())
            x, y = vf.ClientData(h["client_train_indices"], None, 50, fake_cifar()).get("benign_00", "a")
            for _ in range(2):
                vf.BaselineCache(path).get(check, h["theta_0"], x, y, "cpu")
            self.assertEqual(check.baselines, 1)
            vf.BaselineCache(path).get(check, h["theta_0"], x + 1, y, "cpu")
            self.assertEqual(check.baselines, 2)


def export_baeraser(folder, fix_std):
    root = os.path.dirname(HERE)
    tar = subprocess.run(["git", "archive", "origin/baeraser-branch", "baeraser", "model"], cwd=root, capture_output=True)
    if tar.returncode:
        return False
    with tarfile.open(fileobj=io.BytesIO(tar.stdout)) as t:
        t.extractall(folder)
    path = os.path.join(folder, "baeraser", "recovery.py")
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    old, new = "CIFAR10_STD = (0.2470, 0.2435, 0.2616)", "CIFAR10_STD = (0.2023, 0.1994, 0.2010)"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text.replace(old, new) if fix_std else text.replace(new, old))
    return True


class BaeraserContractTests(unittest.TestCase):
    """The real recovery.py of the other team, with a tiny search."""

    def load(self, fix_std, **kw):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        if not export_baeraser(tmp.name, fix_std):
            self.skipTest("origin/baeraser-branch is not available")

        def forget():
            for name in [m for m in sys.modules if m.split(".")[0] in ("baeraser", "model")]:
                del sys.modules[name]
            while tmp.name in sys.path:
                sys.path.remove(tmp.name)
        forget()
        self.addCleanup(forget)
        return vf.RecoveryCheck(tmp.name, **kw)

    def test_wrong_normalization_is_refused(self):
        with self.assertRaisesRegex(ValueError, "normalizes with std"):
            self.load(False)

    def test_full_pipeline_with_a_tiny_search(self):
        check = self.load(True, debug_locations=[(3, 20), (0, 0)], debug_labels=[1])
        check.config.min_eval_samples = 10
        h = build_handoff()
        kd = torch.randn(40, 3, 32, 32)
        report, _ = rp.run(h, h["theta_0"], check, vf.ClientData(h["client_train_indices"], None, 100, fake_cifar()), kd,
                           kd_params=dict(epochs=1, holdout=8, batch_size=16), num_verifiers=2, taus=(0.5,), log=quiet)
        step = report["steps"][0]
        self.assertEqual(sum(step["vote"]["tally"]["counts"].values()), 2)
        self.assertFalse(report["valid_protocol_result"])
        self.assertTrue(all("status" in e for e in step["evidence"].values()))
        json.dumps(report)

    def test_every_vote_bit_is_mapped(self):
        check = self.load(True)
        self.assertTrue(check.valid_protocol_result)
        h = build_handoff()
        x, y = vf.ClientData(h["client_train_indices"], None, 100, fake_cifar()).get("benign_00", "a")
        for bit, want in ((1, "residual"), (0, "clean"), (None, "inconclusive")):
            check.lib.verify_client = lambda *a, **k: {"vote_bit": bit, "post_unlearning_max_asr": 0.5, "status": "s",
                                                       "best_recovered": {}}
            self.assertEqual(check.vote(None, x, y, {}, "cpu")[0], want)


if __name__ == "__main__":
    unittest.main(verbosity=1)
