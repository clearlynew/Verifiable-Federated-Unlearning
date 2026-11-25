"""Tests for the aggregation modes (detection_only / hybrid_filter), the schema-3
handoff fields and the warm-start check in validate_handoff, on synthetic handoffs
(needs numpy + sklearn, not torch).  Run:  python test_aggregation_modes.py

A hybrid handoff is built the way cifar10_crowdguard.py builds it: the round's
global model is G_before + mean of the updates of the clients that were
aggregated, and the record lists those clients.
"""

import copy
import unittest

import numpy as np

import commit_reveal as cr
from experiment_config import (
    AGG_DETECTION_ONLY, AGG_HYBRID_FILTER, ExperimentConfig,
)
from handoff_utils import (
    detection_counts, select_final_m, split_test_indices, stacked_clustering_vote,
)
from validate_handoff import validate

NAMES = [f"benign_{i:02d}" for i in range(4)] + ["malicious_00"]
SEED, PMR, ROUNDS, SAMPLES = 10, 0.2, 4, 10
HONEST = {**{v: [1, 1, 1, 1, 0] for v in NAMES[:4]}, "malicious_00": [1, 1, 1, 1, 1]}
EVERYONE_FLAGGED = {v: [0, 0, 0, 0, 0] for v in NAMES}


def build_handoff(mode=AGG_HYBRID_FILTER, start=0, schema=3, votes=None, init_ckpt=None):
    votes = votes or HONEST
    rng = np.random.default_rng(0)
    ctx = cr.make_context(SEED, len(NAMES), PMR)
    theta_0 = init_ckpt or {
        "w": rng.normal(size=(4, 3)).astype(np.float32),
        "bn.running_var": (np.abs(rng.normal(size=4)) + 1).astype(np.float32),
        "bn.num_batches_tracked": np.array(0, dtype=np.int64),
    }
    float_keys = ["w", "bn.running_var"]
    current = {k: v.copy() for k, v in theta_0.items()}
    history = []
    for r in range(ROUNDS):
        updates = {n: {k: (rng.normal(size=current[k].shape) * 0.1).astype(np.float32)
                       for k in float_keys} for n in NAMES}
        commits, reveals = {}, {}
        for v in NAMES:
            nonce = cr.new_nonce()
            commits[v] = cr.make_commitment(votes[v], r, v, NAMES, nonce, ctx)
            reveals[v] = {"votes": votes[v], "nonce": nonce}
        status, valid = cr.verify_round(commits, reveals, NAMES, r, ctx)
        final = stacked_clustering_vote([reveals[v]["votes"] for v in valid], len(NAMES))
        detected = sorted(n for n, x in zip(NAMES, final) if x == 0)

        filter_active = mode == AGG_HYBRID_FILTER and r >= start
        agg, fallback = list(NAMES), False
        if filter_active:
            agg = [n for n in NAMES if n not in detected]
            if not agg:
                agg, fallback = list(NAMES), True

        before = {k: v.copy() for k, v in current.items()}
        after = dict(before)
        for k in float_keys:
            mean = sum(updates[n][k].astype(np.float64) for n in agg) / len(agg)
            after[k] = (before[k].astype(np.float64) + mean).astype(np.float32)
        current = {k: v.copy() for k, v in after.items()}
        history.append({
            "round": r,
            "updates": updates,
            "attack_active": {n: (n == "malicious_00" and r > 0) for n in NAMES},
            "global_model_before": before,
            "global_model_after": after,
            "votes": {v: dict(zip(NAMES, reveals[v]["votes"])) for v in valid},
            "commit_reveal": {"context": ctx, "commitments": commits,
                              "commitment_digest": cr.commitment_digest(commits, r, ctx),
                              "own_commitment_confirmed": {v: True for v in NAMES},
                              "reveals": reveals,
                              "status": status, "valid_validators": valid},
            "detected_clients": detected,
            "aggregation": AGG_HYBRID_FILTER if filter_active else AGG_DETECTION_ONLY,
            "aggregated_clients": agg,
            "aggregation_fallback_all": fallback,
        })

    kd, ev = split_test_indices(np.repeat(np.arange(10), 1000), 2500, 0)
    perm = np.random.default_rng(1).permutation(50000)
    handoff = {
        "schema_version": schema,
        "theta_0": theta_0,
        "theta_k": current,
        "round_history": history,
        "final_M": select_final_m(history, "frequency", 0.5),
        "final_M_rule": {"rule": "frequency", "tau": 0.5, "rounds": ROUNDS},
        "detection_counts": detection_counts(history),
        "ground_truth_malicious_clients": ["malicious_00"],
        "config": {"seed": SEED, "num_clients": len(NAMES), "pmr": PMR, "rounds": ROUNDS,
                   "samples_per_client": SAMPLES, "kd_reference_size": 2500,
                   "tamper_test": False, "aggregation_mode": mode,
                   "filter_start_round": start},
        "aggregation": {"mode": mode, "filter_start_round": start},
        "init": {"mode": "cold_random_init"},
        "trigger": {},
        "client_train_indices": {n: perm[i * SAMPLES:(i + 1) * SAMPLES].tolist()
                                 for i, n in enumerate(NAMES)},
        "test_split": {"seed": 0, "kd_reference_size": 2500,
                       "kd_indices": kd, "eval_indices": ev},
        "environment": {},
    }
    if schema == 2:                      # legacy layout: no top-level aggregation/init
        del handoff["aggregation"], handoff["init"]
        for key in ("aggregation_mode", "filter_start_round"):
            del handoff["config"][key]
    return handoff


def errors_of(handoff, **kw):
    return validate(handoff, **kw)["errors"]


class AggregationModeTests(unittest.TestCase):
    def test_detection_only_schema3_passes(self):
        h = build_handoff(mode=AGG_DETECTION_ONLY)
        self.assertEqual(errors_of(h), [])
        self.assertTrue(all(len(r["aggregated_clients"]) == 5 for r in h["round_history"]))

    def test_hybrid_from_round_zero_passes_and_filters(self):
        h = build_handoff(mode=AGG_HYBRID_FILTER, start=0)
        self.assertEqual(errors_of(h), [])
        for r in h["round_history"]:
            self.assertNotIn("malicious_00", r["aggregated_clients"])

    def test_delayed_filter_passes(self):
        h = build_handoff(mode=AGG_HYBRID_FILTER, start=2)
        self.assertEqual(errors_of(h), [])
        modes = [r["aggregation"] for r in h["round_history"]]
        self.assertEqual(modes, [AGG_DETECTION_ONLY, AGG_DETECTION_ONLY,
                                 AGG_HYBRID_FILTER, AGG_HYBRID_FILTER])
        self.assertIn("malicious_00", h["round_history"][1]["aggregated_clients"])
        self.assertNotIn("malicious_00", h["round_history"][2]["aggregated_clients"])

    def test_everyone_flagged_falls_back_to_all(self):
        h = build_handoff(mode=AGG_HYBRID_FILTER, start=0, votes=EVERYONE_FLAGGED)
        self.assertTrue(all(r["aggregation_fallback_all"] for r in h["round_history"]))
        self.assertEqual(errors_of(h), [])

    def test_legacy_schema2_hybrid_handoff_still_validates(self):
        # the earlier Kaggle hybrid runs: schema 2, per-round hybrid fields, no
        # aggregation_mode in the config
        self.assertEqual(errors_of(build_handoff(schema=2)), [])

    def test_legacy_schema2_without_aggregation_fields_is_read_as_everyone(self):
        h = build_handoff(mode=AGG_DETECTION_ONLY, schema=2)
        for r in h["round_history"]:
            for key in ("aggregation", "aggregated_clients", "aggregation_fallback_all"):
                del r[key]
        self.assertEqual(errors_of(h), [])

    # ---- things that must be caught ----------------------------------------
    def mutate(self, fn, **build):
        h = build_handoff(**build)
        fn(h)
        return errors_of(h)

    def test_flagged_client_aggregated_in_hybrid_round_is_caught(self):
        errs = self.mutate(lambda h: h["round_history"][1].update(aggregated_clients=list(NAMES)))
        self.assertTrue(any("hybrid_filter round aggregated" in e for e in errs), errs)

    def test_hybrid_record_but_weights_from_everyone_is_caught(self):
        # the global model was averaged over all clients although the round says it
        # filtered: the weight identity must fail
        h = build_handoff(mode=AGG_DETECTION_ONLY)
        for r in h["round_history"]:
            r["aggregation"] = AGG_HYBRID_FILTER
            r["aggregated_clients"] = [n for n in NAMES if n != "malicious_00"]
        self.assertTrue(any("mean(updates)" in e for e in errors_of(h)))

    def test_mode_disagreeing_with_config_is_caught(self):
        errs = self.mutate(lambda h: h["config"].update(aggregation_mode=AGG_DETECTION_ONLY))
        self.assertTrue(any("implies" in e for e in errs), errs)

    def test_filter_start_disagreeing_with_config_is_caught(self):
        errs = self.mutate(lambda h: h["config"].update(filter_start_round=2), start=0)
        self.assertTrue(any("implies" in e for e in errs), errs)

    def test_schema3_missing_aggregated_clients_is_caught(self):
        def drop(h):
            del h["round_history"][0]["aggregated_clients"]
        self.assertTrue(any("requires `aggregated_clients`" in e for e in self.mutate(drop)))

    def test_unknown_client_in_aggregated_clients_is_caught(self):
        errs = self.mutate(lambda h: h["round_history"][0].update(aggregated_clients=["x"]))
        self.assertTrue(any("unknown clients" in e for e in errs), errs)

    def test_empty_aggregated_clients_is_caught(self):
        errs = self.mutate(lambda h: h["round_history"][0].update(aggregated_clients=[]))
        self.assertTrue(errs)

    def test_fallback_flag_without_everyone_flagged_is_caught(self):
        def flip(h):
            h["round_history"][0]["aggregation_fallback_all"] = True
        errs = self.mutate(flip)
        self.assertTrue(any("fallback" in e for e in errs), errs)

    def test_detection_only_round_that_leaves_a_client_out_is_caught(self):
        def drop_one(h):
            h["round_history"][0]["aggregated_clients"] = NAMES[:-1]
        errs = self.mutate(drop_one, mode=AGG_DETECTION_ONLY)
        self.assertTrue(any("must aggregate every client" in e for e in errs), errs)

    def test_unknown_aggregation_mode_is_caught(self):
        errs = self.mutate(lambda h: h["round_history"][0].update(aggregation="median"))
        self.assertTrue(any("unknown aggregation mode" in e for e in errs), errs)

    def test_theta_k_not_matching_aggregated_deltas_is_caught(self):
        def bump(h):
            h["theta_k"]["w"] = h["theta_k"]["w"] + np.float32(1.0)
            h["round_history"][-1]["global_model_after"]["w"] = h["theta_k"]["w"]
        errs = self.mutate(bump)
        self.assertTrue(errs)


class InitCheckpointTests(unittest.TestCase):
    def test_matching_checkpoint_passes(self):
        h = build_handoff()
        ckpt = {"state_dict": copy.deepcopy(h["theta_0"]), "meta": {}}
        result = validate(h, init_checkpoint=ckpt)
        self.assertEqual(result["errors"], [])
        self.assertTrue(any("exactly the init checkpoint" in n for n in result["notes"]))

    def test_bare_state_dict_checkpoint_passes(self):
        h = build_handoff()
        self.assertEqual(errors_of(h, init_checkpoint=copy.deepcopy(h["theta_0"])), [])

    def test_different_checkpoint_is_caught(self):
        h = build_handoff()
        other = copy.deepcopy(h["theta_0"])
        other["w"] = other["w"] + np.float32(1e-3)
        self.assertTrue(any("differs from the init checkpoint" in e
                            for e in errors_of(h, init_checkpoint=other)))

    def test_key_mismatch_is_caught(self):
        h = build_handoff()
        other = {k: v for k, v in h["theta_0"].items() if k != "w"}
        self.assertTrue(any("different keys" in e for e in errors_of(h, init_checkpoint=other)))

    def test_warm_run_without_hash_warns(self):
        h = build_handoff()
        h["init"] = {"mode": "warm_central_pretrain"}
        self.assertTrue(any("checkpoint hash" in w for w in validate(h)["warnings"]))


class ConfigTests(unittest.TestCase):
    def test_defaults_reproduce_the_original_behaviour(self):
        c = ExperimentConfig()
        c.validate()
        self.assertEqual((c.aggregation_mode, c.filter_start_round, c.init_checkpoint),
                         (AGG_DETECTION_ONLY, 0, None))

    def test_hybrid_and_delayed_configs_validate(self):
        ExperimentConfig(aggregation_mode=AGG_HYBRID_FILTER).validate()
        ExperimentConfig(aggregation_mode=AGG_HYBRID_FILTER, filter_start_round=3).validate()

    def test_bad_values_are_rejected(self):
        for kw in ({"aggregation_mode": "median"},
                   {"filter_start_round": -1},
                   {"aggregation_mode": AGG_HYBRID_FILTER, "filter_start_round": 10},
                   {"init_checkpoint": "w.pt", "partition": "dirichlet"}):
            with self.assertRaises(ValueError, msg=str(kw)):
                ExperimentConfig(**kw).validate()

    def test_warm_start_iid_is_allowed(self):
        ExperimentConfig(init_checkpoint="warm.pt", partition="iid").validate()

    def test_new_fields_are_in_the_recorded_config(self):
        d = ExperimentConfig(aggregation_mode=AGG_HYBRID_FILTER, filter_start_round=3,
                             init_checkpoint="warm.pt").to_dict()
        self.assertEqual((d["aggregation_mode"], d["filter_start_round"], d["init_checkpoint"]),
                         (AGG_HYBRID_FILTER, 3, "warm.pt"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
