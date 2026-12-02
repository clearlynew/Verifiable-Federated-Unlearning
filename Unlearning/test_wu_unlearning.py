"""Tests for wu_unlearning.py (needs torch; no CIFAR-10 data).  Run:  python test_wu_unlearning.py

The subtraction tests build small synthetic handoffs whose global models follow the same rule as
cifar10_crowdguard.py (after = before + mean of the aggregated clients' updates), so the
identities the Wu stage relies on can be checked exactly.
"""

import inspect
import unittest

import torch

import wu_unlearning as wu
from lightweight_resnet18 import LightweightResNet18

NAMES = [f"benign_{i:02d}" for i in range(5)] + ["malicious_00", "malicious_01"]
ROUNDS = 4


def build_handoff(aggregated=None, seed=0, final_m=("malicious_00", "malicious_01")):
    """aggregated: {round: [clients]} overriding the default 'everyone' (hybrid-style rounds)."""
    g = torch.Generator().manual_seed(seed)
    shapes = {"w": (4, 3), "bn.running_var": (4,)}
    theta_0 = {k: torch.rand(s, generator=g) + 1.0 for k, s in shapes.items()}
    theta_0["bn.num_batches_tracked"] = torch.tensor(0)
    current = {k: v.clone() for k, v in theta_0.items()}
    history = []
    for r in range(ROUNDS):
        agg = sorted((aggregated or {}).get(r, NAMES))
        updates = {n: {k: (torch.randn(s, generator=g) * 0.1) for k, s in shapes.items()}
                   for n in NAMES}
        after = {k: v.clone() for k, v in current.items()}
        for k in shapes:
            after[k] = current[k] + sum(updates[n][k] for n in agg) / len(agg)
        history.append({"round": r, "updates": updates, "aggregated_clients": agg,
                        "global_model_before": current, "global_model_after": after})
        current = after
    return {"theta_0": theta_0, "theta_k": current, "round_history": history,
            "final_M": list(final_m), "ground_truth_malicious_clients": ["malicious_00", "malicious_01"],
            "test_split": {"kd_indices": []}}


def close(a, b, atol=1e-5):
    return set(a) == set(b) and all(torch.allclose(a[k].double(), b[k].double(), atol=atol) for k in a)


class SubtractionTests(unittest.TestCase):
    def test_empty_M_is_the_identity_for_both_variants(self):
        h = build_handoff()
        for variant in wu.VARIANTS:
            out, _ = wu.subtract_updates(h, [], variant)
            self.assertTrue(close(out, h["theta_k"]), variant)

    def test_reaverage_variant_matches_the_direct_formula(self):
        h = build_handoff()
        M = ["malicious_00", "malicious_01"]
        out, info = wu.subtract_updates(h, M, "reaverage")
        rest = [n for n in NAMES if n not in M]
        expect = {k: h["theta_0"][k].double().clone() for k in ("w", "bn.running_var")}
        for rec in h["round_history"]:
            for k in expect:
                expect[k] += sum(rec["updates"][n][k].double() for n in rest) / len(rest)
        for k in expect:
            self.assertTrue(torch.allclose(out[k].double(), expect[k], atol=1e-5), k)
        self.assertEqual(info["m_updates_removed"], 2 * ROUNDS)

    def test_lazy_variant_removes_the_share_of_each_round(self):
        h = build_handoff()
        M = ["malicious_00"]
        out, _ = wu.subtract_updates(h, M, "lazy")
        expect = h["theta_k"]["w"].double().clone()
        for rec in h["round_history"]:
            expect -= rec["updates"]["malicious_00"]["w"].double() / len(NAMES)
        self.assertTrue(torch.allclose(out["w"].double(), expect, atol=1e-5))

    def test_reaverage_minus_lazy_is_the_renormalisation_term(self):
        h = build_handoff()
        M = ["malicious_00", "malicious_01"]
        w, _ = wu.subtract_updates(h, M, "reaverage")
        p, _ = wu.subtract_updates(h, M, "lazy")
        rest = [n for n in NAMES if n not in M]
        diff = torch.zeros(4, 3, dtype=torch.float64)
        for rec in h["round_history"]:
            s = sum(rec["updates"][n]["w"].double() for n in rest)
            diff += s / len(rest) - s / len(NAMES)
        self.assertTrue(torch.allclose(w["w"].double() - p["w"].double(), diff, atol=1e-5))

    def test_removing_every_attacker_when_benign_clients_do_not_move(self):
        # benign updates are zero and only the attackers move the model: the unlearned model is
        # theta_0 under either variant
        h = build_handoff()
        for rec in h["round_history"]:
            for n in NAMES:
                if n.startswith("benign"):
                    for k in rec["updates"][n]:
                        rec["updates"][n][k] = torch.zeros_like(rec["updates"][n][k])
        before = h["theta_0"]
        # rebuild theta_k consistently
        cur = {k: v.clone() for k, v in before.items()}
        for rec in h["round_history"]:
            for k in ("w", "bn.running_var"):
                cur[k] = cur[k] + sum(rec["updates"][n][k] for n in NAMES) / len(NAMES)
        h["theta_k"] = cur
        for variant in wu.VARIANTS:
            out, _ = wu.subtract_updates(h, ["malicious_00", "malicious_01"], variant)
            self.assertTrue(close({k: out[k] for k in ("w", "bn.running_var")},
                                  {k: before[k] for k in ("w", "bn.running_var")}), variant)

    def test_only_aggregated_rounds_are_subtracted_in_a_filtered_history(self):
        # malicious_00 is aggregated in round 0 only; later rounds filtered it out
        later = [n for n in NAMES if n != "malicious_00"]
        h = build_handoff(aggregated={1: later, 2: later, 3: later})
        out, info = wu.subtract_updates(h, ["malicious_00"], "lazy")
        expect = h["theta_k"]["w"].double() - h["round_history"][0]["updates"]["malicious_00"]["w"].double() / len(NAMES)
        self.assertTrue(torch.allclose(out["w"].double(), expect, atol=1e-5))
        self.assertEqual(info["m_updates_removed"], 1)
        self.assertEqual(info["rounds_touching_M"], 1)

    def test_reaverage_uses_the_recorded_aggregation_sets(self):
        later = [n for n in NAMES if n != "malicious_00"]
        h = build_handoff(aggregated={2: later, 3: later})
        out, info = wu.subtract_updates(h, ["malicious_00"], "reaverage")
        expect = h["theta_0"]["w"].double().clone()
        for rec in h["round_history"]:
            agg = [n for n in rec["aggregated_clients"] if n != "malicious_00"]
            expect += sum(rec["updates"][n]["w"].double() for n in agg) / len(agg)
        self.assertTrue(torch.allclose(out["w"].double(), expect, atol=1e-5))
        self.assertEqual(info["m_updates_removed"], 2)       # rounds 0 and 1 only

    def test_round_with_no_benign_client_left_is_skipped_not_nan(self):
        h = build_handoff(aggregated={1: ["malicious_00", "malicious_01"]})
        out, info = wu.subtract_updates(h, ["malicious_00", "malicious_01"], "reaverage")
        self.assertEqual(info["rounds_skipped_no_benign_left"], 1)
        for v in out.values():
            if torch.is_floating_point(v):
                self.assertTrue(torch.isfinite(v).all())

    def test_running_variance_is_clamped_and_counted(self):
        h = build_handoff()
        h["theta_k"]["bn.running_var"] = torch.full((4,), 0.01)
        for rec in h["round_history"]:
            rec["updates"]["malicious_00"]["bn.running_var"] = torch.full((4,), 5.0)
        out, info = wu.subtract_updates(h, ["malicious_00"], "lazy")
        self.assertTrue((out["bn.running_var"] >= 0).all())
        self.assertGreater(info["running_var_clamped"], 0)

    def test_integer_buffers_are_copied_from_theta_k(self):
        h = build_handoff()
        h["theta_k"]["bn.num_batches_tracked"] = torch.tensor(1234)
        for variant in wu.VARIANTS:
            out, _ = wu.subtract_updates(h, ["malicious_00"], variant)
            self.assertEqual(int(out["bn.num_batches_tracked"]), 1234)

    def test_schema2_handoff_without_aggregated_clients_means_everyone(self):
        h = build_handoff()
        for rec in h["round_history"]:
            del rec["aggregated_clients"]
        out, _ = wu.subtract_updates(h, [], "reaverage")
        self.assertTrue(close(out, h["theta_k"]))

    def test_unknown_variant_is_rejected(self):
        with self.assertRaises(ValueError):
            wu.subtract_updates(build_handoff(), ["malicious_00"], "median")


class DesignPropertyTests(unittest.TestCase):
    """Properties the architecture (Sections 6-7, 14) requires of this stage."""

    def test_single_target_reduces_exactly_to_wus_adopted_equation_1(self):
        # Wu et al. Eq. 1 (the "lazy learning strategy"), without the correction term:
        #   M'_K = M_K - (1/N) * sum_t dM_{t,i}
        h = build_handoff()
        i, N = "malicious_00", len(NAMES)
        keys = ("w", "bn.running_var")
        expect = {k: h["theta_k"][k].double().clone() for k in keys}
        for rec in h["round_history"]:
            for k in keys:
                expect[k] -= rec["updates"][i][k].double() / N
        out, _ = wu.subtract_updates(h, [i])                    # default variant
        self.assertEqual(wu.VARIANTS[0], "lazy")
        for k in keys:
            self.assertTrue(torch.allclose(out[k].double(), expect[k], atol=1e-5), k)

    def test_reaverage_single_target_is_the_initial_attempt_the_paper_rejects(self):
        #   M'_K = M_0 + N/(N-1) * sum_t dM_t - 1/(N-1) * sum_t dM_{t,i},   dM_t = global update of round t
        h = build_handoff()
        i, N = "malicious_00", len(NAMES)
        keys = ("w", "bn.running_var")
        expect = {k: h["theta_0"][k].double().clone() for k in keys}
        for rec in h["round_history"]:
            for k in keys:
                d_global = rec["global_model_after"][k].double() - rec["global_model_before"][k].double()
                expect[k] += N / (N - 1) * d_global - rec["updates"][i][k].double() / (N - 1)
        out, _ = wu.subtract_updates(h, [i], "reaverage")
        for k in keys:
            self.assertTrue(torch.allclose(out[k].double(), expect[k], atol=1e-5), k)

    def test_the_two_rules_differ_so_the_choice_matters(self):
        h = build_handoff()
        a, _ = wu.subtract_updates(h, ["malicious_00"], "lazy")
        b, _ = wu.subtract_updates(h, ["malicious_00"], "reaverage")
        self.assertGreater(float((a["w"] - b["w"]).abs().max()), 1e-4)

    def test_no_correction_term_is_added(self):
        # epsilon_t is left to the KD step: with skip_kd the result is exactly the subtraction
        h = build_handoff()
        res = wu.unlearn(h, ["malicious_00"], None, skip_kd=True)
        direct, _ = wu.subtract_updates(h, ["malicious_00"])      # default variant
        self.assertTrue(all(torch.equal(res["theta_u"][k], direct[k]) for k in direct))

    def test_teacher_is_the_pre_unlearning_model_and_repeating_restarts_from_it(self):
        h = build_handoff()
        before = {k: v.clone() for k, v in h["theta_k"].items()}
        a = wu.unlearn(h, ["malicious_00"], None, skip_kd=True)
        b = wu.unlearn(h, ["malicious_00", "malicious_01"], None, skip_kd=True)
        self.assertTrue(all(torch.equal(h["theta_k"][k], before[k]) for k in before))   # input untouched
        self.assertTrue(all(torch.equal(a["theta_k"][k], before[k]) and torch.equal(b["theta_k"][k], before[k])
                            for k in before))

    def test_historical_state_bytes_counts_every_retained_update(self):
        h = build_handoff()
        per_client = sum(t.numel() * t.element_size() for t in h["round_history"][0]["updates"]["benign_00"].values())
        self.assertEqual(wu.historical_state_bytes(h), per_client * len(NAMES) * ROUNDS)

    def test_macro_f1_on_a_known_example(self):
        pred, true = torch.tensor([0, 0, 1, 1]), torch.tensor([0, 1, 1, 1])
        # class 0: tp1 fp1 fn0 -> 2/3 ; class 1: tp2 fp0 fn1 -> 4/5 ; macro = 11/15
        self.assertAlmostEqual(wu.macro_f1(pred, true, num_classes=2), 11 / 15, places=6)
        self.assertAlmostEqual(wu.macro_f1(true, true, num_classes=2), 1.0, places=6)

    def test_stage_runtimes_are_reported(self):
        h = build_handoff()
        res = wu.unlearn(h, ["malicious_00"], None, skip_kd=True)
        self.assertIn("subtraction_seconds", res["info"])
        self.assertNotIn("kd_seconds", res["info"])


class TeacherRoundTests(unittest.TestCase):
    def test_teacher_round_swaps_theta_k_for_that_rounds_global_model(self):
        h = build_handoff()
        out = wu.handoff_with_teacher_round(h, 1)
        self.assertTrue(all(torch.equal(out["theta_k"][k], h["round_history"][1]["global_model_after"][k])
                            for k in h["theta_k"]))

    def test_the_last_round_is_theta_k_itself(self):
        h = build_handoff()
        out = wu.handoff_with_teacher_round(h, ROUNDS - 1)
        self.assertTrue(all(torch.equal(out["theta_k"][k], h["theta_k"][k]) for k in h["theta_k"]))

    def test_the_input_handoff_is_not_modified(self):
        h = build_handoff()
        before = {k: v.clone() for k, v in h["theta_k"].items()}
        wu.handoff_with_teacher_round(h, 0)
        self.assertTrue(all(torch.equal(h["theta_k"][k], before[k]) for k in before))

    def test_out_of_range_round_is_rejected(self):
        h = build_handoff()
        for bad in (-1, ROUNDS, 99):
            with self.assertRaises(IndexError):
                wu.handoff_with_teacher_round(h, bad)

    def test_force_kd_runs_from_an_earlier_round_model(self):
        # a clean handoff (empty M): the teacher is the round-0 model, the student starts from it too
        torch.manual_seed(0)
        model = LightweightResNet18()
        states = [{k: (v + 0.01 * i * torch.randn_like(v) if torch.is_floating_point(v) else v.clone())
                   for k, v in model.state_dict().items()} for i in range(3)]
        h = {"theta_0": states[0], "theta_k": states[2], "final_M": [],
             "round_history": [{"global_model_after": st, "updates": {}} for st in states]}
        out = wu.handoff_with_teacher_round(h, 0)
        res = wu.unlearn(out, [], torch.randn(96, 3, 32, 32), force_kd=True, epochs=1, batch_size=32, holdout=16)
        self.assertTrue(all(torch.equal(res["theta_k"][k], states[0][k]) for k in states[0]))
        self.assertTrue(res["info"]["forced_kd"])


class ResolveMTests(unittest.TestCase):
    def test_default_is_the_handoffs_final_M(self):
        h = build_handoff(final_m=("malicious_00",))
        self.assertEqual(wu.resolve_m(h), ["malicious_00"])

    def test_explicit_list_and_drop(self):
        h = build_handoff()
        self.assertEqual(wu.resolve_m(h, m=["benign_01", "malicious_00"]), ["benign_01", "malicious_00"])
        self.assertEqual(wu.resolve_m(h, drop=["malicious_01"]), ["malicious_00"])

    def test_unknown_client_is_rejected(self):
        with self.assertRaises(ValueError):
            wu.resolve_m(build_handoff(), m=["nobody"])

    def test_tau_recomputes_the_frequency_set(self):
        h = build_handoff()
        for r, rec in enumerate(h["round_history"]):
            rec["detected_clients"] = ["malicious_00"] + (["malicious_01"] if r < 2 else [])
        self.assertEqual(wu.resolve_m(h, tau=0.5), ["malicious_00", "malicious_01"])
        self.assertEqual(wu.resolve_m(h, tau=0.75), ["malicious_00"])


class DistillTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.images = torch.randn(512, 3, 32, 32)
        self.eval_images = torch.randn(256, 3, 32, 32)      # never used for training
        model = LightweightResNet18()
        with torch.no_grad():
            model.fc.weight.mul_(30.0)                        # a confident teacher, not a near-uniform one
            model.train()
            for i in range(0, 512, 32):                       # give BatchNorm running stats that match the data
                model(self.images[i:i + 32])
        self.teacher = {k: v.clone() for k, v in model.state_dict().items()}

    def noisy_student(self, scale=0.2):
        torch.manual_seed(1)
        return {k: (v + scale * torch.randn_like(v) * (v.abs().mean() + 1e-3)
                    if torch.is_floating_point(v) and not k.endswith("running_var") else v.clone())
                for k, v in self.teacher.items()}

    def test_distillation_pulls_the_student_toward_the_teacher(self):
        student = self.noisy_student()
        t_model, s_before = LightweightResNet18(), LightweightResNet18()
        t_model.load_state_dict(self.teacher)
        s_before.load_state_dict(student)
        t_logits = wu._logits(t_model, self.eval_images, 32, "cpu")
        kl_before = float(wu.kd_loss(wu._logits(s_before, self.eval_images, 32, "cpu"), t_logits, 1.0))
        out, hist = wu.distill(self.teacher, student, self.images, temperature=4.0, epochs=10,
                               lr=0.01, batch_size=32, holdout=32, seed=0)
        s_after = LightweightResNet18()
        s_after.load_state_dict(out)
        kl_after = float(wu.kd_loss(wu._logits(s_after, self.eval_images, 32, "cpu"), t_logits, 1.0))
        self.assertEqual(len(hist), 10)
        self.assertLess(hist[-1]["train_loss"], hist[0]["train_loss"])
        self.assertGreater(kl_before, 0.3)               # the starting student really is far from the teacher (noise level is ~0.01)
        print(f"\n   held-out KL(T=1): before {kl_before:.3f} -> after {kl_after:.3f}")
        # On unseen random images the gap cannot be closed completely (480 noise images do not pin
        # down the teacher everywhere; it plateaus at roughly 2-16% of the starting KL), so require a
        # large reduction, not zero.
        self.assertLess(kl_after, 0.3 * kl_before)

    def test_output_is_a_loadable_state_dict_and_theta_k_is_untouched(self):
        before = {k: v.clone() for k, v in self.teacher.items()}
        out, _ = wu.distill(self.teacher, self.noisy_student(), self.images, epochs=1,
                            batch_size=32, holdout=32)
        LightweightResNet18().load_state_dict(out, strict=True)
        self.assertTrue(all(torch.equal(before[k], self.teacher[k]) for k in before))

    def test_distillation_is_deterministic_for_a_seed(self):
        a, _ = wu.distill(self.teacher, self.noisy_student(), self.images, epochs=1, batch_size=32, holdout=32, seed=3)
        b, _ = wu.distill(self.teacher, self.noisy_student(), self.images, epochs=1, batch_size=32, holdout=32, seed=3)
        self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))

    def test_no_labels_can_be_passed(self):
        params = set(inspect.signature(wu.distill).parameters)
        self.assertFalse(params & {"labels", "targets", "y", "label"})

    def test_kd_loss_is_zero_for_identical_logits_and_scaled_by_T_squared(self):
        z = torch.randn(8, 10)
        self.assertAlmostEqual(float(wu.kd_loss(z, z, 4.0)), 0.0, places=6)
        a, b = torch.randn(8, 10), torch.randn(8, 10)
        t = 3.0
        manual = torch.nn.functional.kl_div(torch.log_softmax(a / t, 1), torch.softmax(b / t, 1),
                                            reduction="batchmean") * t * t
        self.assertAlmostEqual(float(wu.kd_loss(a, b, t)), float(manual), places=5)

    def test_too_few_kd_images_is_an_error(self):
        with self.assertRaises(ValueError):
            wu.distill(self.teacher, self.teacher, self.images[:10], holdout=9)


class UnlearnTests(unittest.TestCase):
    def real_handoff(self):
        torch.manual_seed(0)
        model = LightweightResNet18()
        theta_0 = {k: v.clone() for k, v in model.state_dict().items()}
        names = ["benign_00", "benign_01", "benign_02", "malicious_00"]
        current = {k: v.clone() for k, v in theta_0.items()}
        history = []
        for r in range(2):
            updates = {n: {k: (torch.randn_like(v) * 0.01 if torch.is_floating_point(v) else torch.zeros_like(v))
                           for k, v in theta_0.items()} for n in names}
            after = {k: (current[k] + sum(updates[n][k] for n in names) / len(names)
                         if torch.is_floating_point(current[k]) else current[k].clone()) for k in current}
            history.append({"round": r, "updates": updates, "aggregated_clients": names,
                            "global_model_before": current, "global_model_after": after})
            current = after
        return {"theta_0": theta_0, "theta_k": current, "round_history": history,
                "final_M": ["malicious_00"], "ground_truth_malicious_clients": ["malicious_00"]}

    def test_empty_M_is_a_no_op_that_returns_theta_k(self):
        h = self.real_handoff()
        res = wu.unlearn(h, [], None)
        self.assertTrue(res["info"]["no_op"])
        self.assertTrue(all(torch.equal(res["theta_u"][k], h["theta_k"][k]) for k in h["theta_k"]))

    def test_skip_kd_returns_the_subtracted_model(self):
        h = self.real_handoff()
        res = wu.unlearn(h, ["malicious_00"], None, skip_kd=True)
        self.assertTrue(all(torch.equal(res["theta_u"][k], res["theta_sub"][k]) for k in res["theta_u"]))
        self.assertFalse(res["info"]["no_op"])

    def test_force_kd_with_empty_M_runs_kd_from_theta_k(self):
        h = self.real_handoff()
        res = wu.unlearn(h, [], torch.randn(96, 3, 32, 32), force_kd=True, epochs=2, batch_size=32, holdout=16)
        self.assertFalse(res["info"]["no_op"])
        self.assertTrue(res["info"]["forced_kd"])
        self.assertEqual(res["info"]["m_updates_removed"], 0)
        # nothing was subtracted: the student starts from theta_k itself
        self.assertTrue(all(torch.equal(res["theta_sub"][k], h["theta_k"][k]) for k in h["theta_k"]))
        self.assertEqual(len(res["history"]), 2)
        LightweightResNet18().load_state_dict(res["theta_u"], strict=True)

    def test_force_kd_changes_nothing_when_M_is_not_empty(self):
        h = self.real_handoff()
        res = wu.unlearn(h, ["malicious_00"], None, skip_kd=True, force_kd=True)
        self.assertNotIn("forced_kd", res["info"])
        direct, _ = wu.subtract_updates(h, ["malicious_00"])
        self.assertTrue(all(torch.equal(res["theta_u"][k], direct[k]) for k in direct))

    def test_force_kd_with_skip_kd_returns_theta_k(self):
        h = self.real_handoff()
        res = wu.unlearn(h, [], None, skip_kd=True, force_kd=True)
        self.assertTrue(all(torch.equal(res["theta_u"][k], h["theta_k"][k]) for k in h["theta_k"]))

    def test_full_stage_runs_and_the_result_loads_strictly(self):
        h = self.real_handoff()
        res = wu.unlearn(h, ["malicious_00"], torch.randn(96, 3, 32, 32), epochs=2,
                         batch_size=32, holdout=16)
        LightweightResNet18().load_state_dict(res["theta_u"], strict=True)
        self.assertEqual(len(res["history"]), 2)
        for v in res["theta_u"].values():
            if torch.is_floating_point(v):
                self.assertTrue(torch.isfinite(v).all())

    def test_checkpoint_round_trip_with_weights_only_load(self):
        import os, tempfile
        h = self.real_handoff()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "u.pt")
            wu.save_checkpoint(path, h["theta_k"], {"M": ["malicious_00"], "variant": "reaverage", "kd": {"epochs": 2}})
            obj = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(obj["meta"]["M"], ["malicious_00"])
            LightweightResNet18().load_state_dict(obj["state_dict"], strict=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
