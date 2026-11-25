="""Audit a CrowdGuard handoff file (schema version 2 or 3).

    python validate_handoff.py outputs/crowdguard_handoff.pt [--init-checkpoint warm.pt]

Checks (exit code 1 if any ERROR):
  * required fields, round count, all clients present in every round
  * weight bookkeeping: theta_0 / theta_k / round chain, and
        G_after = G_before + mean_{i in A_t}(delta_i)   for every round
        theta_k = theta_0 + sum_t (1/|A_t|) * sum_{i in A_t} delta_i^t
    where A_t is the set of clients aggregated in round t: every client in
    detection-only rounds, and every client that was not flagged in hybrid-filter
    rounds (the identity the Wu historical-update subtraction relies on)
  * aggregation record: `aggregated_clients` is consistent with the round's mode,
    the recorded detections and the run configuration (schema 3; schema-2 handoffs
    without the field are read as "everyone aggregated")
  * optionally (--init-checkpoint): theta_0 is exactly the warm-start checkpoint
  * commit-reveal: the commitment digest matches the commitment list, every
    commitment is recomputed from its reveal, recorded statuses must match,
    and only valid reveals appear in `votes`
  * the per-round detections M_t are recomputed from the revealed votes with
    the same stacked-clustering code, and must equal the recorded ones
  * final M and detection counts match the recorded rule / tau
  * client partitions and the KD / evaluation test split are disjoint and
    correctly sized
"""

import argparse
import sys

import numpy as np

import commit_reveal as cr
from handoff_utils import detection_counts, select_final_m, stacked_clustering_vote

SUPPORTED_SCHEMAS = (2, 3)
AGG_DETECTION_ONLY = "detection_only"
AGG_HYBRID_FILTER = "hybrid_filter"

REQUIRED_KEYS = (
    "schema_version", "theta_0", "theta_k", "round_history", "final_M",
    "final_M_rule", "detection_counts", "ground_truth_malicious_clients",
    "config", "trigger", "client_train_indices", "test_split", "environment",
)
NUM_TRAIN_IMAGES = 50000
NUM_TEST_IMAGES = 10000


def _np(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _float_keys(state):
    return [k for k, v in state.items() if np.issubdtype(_np(v).dtype, np.floating)]


def _max_rel_err(a, b):
    a = _np(a).astype(np.float64)
    b = _np(b).astype(np.float64)
    scale = max(1.0, float(np.abs(b).max()) if b.size else 1.0)
    return float(np.abs(a - b).max()) / scale if a.size else 0.0


def _state_gap(a, b, keys):
    return max((_max_rel_err(a[k], b[k]) for k in keys), default=0.0)


def _mean_update(rec, agg, key):
    return sum(_np(rec["updates"][n][key]).astype(np.float64) for n in agg) / len(agg)


def validate(handoff, rtol=1e-5, init_checkpoint=None):
    """Return dict(errors=[...], warnings=[...], notes=[...]).

    init_checkpoint: optional warm-start checkpoint (a loaded state_dict, or a
    dict with a "state_dict" entry); theta_0 must equal it exactly.
    """
    errors, warnings, notes = [], [], []

    def err(msg):
        errors.append(msg)

    missing = [k for k in REQUIRED_KEYS if k not in handoff]
    if missing:
        err(f"missing required fields: {missing}")
        return {"errors": errors, "warnings": warnings, "notes": notes}
    if handoff["schema_version"] not in SUPPORTED_SCHEMAS:
        err(f"unsupported schema_version {handoff['schema_version']!r} "
            f"(expected one of {SUPPORTED_SCHEMAS})")
        return {"errors": errors, "warnings": warnings, "notes": notes}

    config = handoff["config"]
    history = handoff["round_history"]
    n_clients = config["num_clients"]
    context = cr.make_context(config["seed"], n_clients, config["pmr"])

    if config.get("tamper_test"):
        warnings.append("config.tamper_test is True: this run is a self-test, "
                        "its results must not be used")
    if len(history) != config["rounds"]:
        err(f"{len(history)} rounds recorded but config.rounds = {config['rounds']}")

    names = sorted(history[0]["updates"].keys()) if history else []
    if len(names) != n_clients:
        err(f"round 0 has {len(names)} clients, config.num_clients = {n_clients}")
    if any(("malicious" in n or "benign" in n) for n in names):
        notes.append("client IDs reveal ground truth (benign_*/malicious_*); fine for "
                     "internal use, anonymize before a blind downstream stage")
    truth = set(handoff["ground_truth_malicious_clients"])
    if not truth <= set(names):
        err(f"ground truth {sorted(truth - set(names))} is not among the clients")

    # ---- per-round checks ---------------------------------------------------
    float_keys = _float_keys(handoff["theta_0"])
    structure_ok = True
    schema = handoff["schema_version"]
    agg_cfg = handoff.get("aggregation") or {}
    cfg_mode = config.get("aggregation_mode", agg_cfg.get("mode"))
    cfg_start = config.get("filter_start_round", agg_cfg.get("filter_start_round", 0))
    if schema >= 3 and cfg_mode not in (AGG_DETECTION_ONLY, AGG_HYBRID_FILTER):
        err(f"config.aggregation_mode {cfg_mode!r} is not a known mode")
    aggregated_by_round = {}
    for i, rec in enumerate(history):
        tag = f"round {i}"
        if rec.get("round") != i:
            err(f"{tag}: record says round={rec.get('round')}")
        if sorted(rec["updates"].keys()) != names:
            err(f"{tag}: client set differs from round 0")
            structure_ok = False
            continue
        if sorted(rec["attack_active"].keys()) != names:
            err(f"{tag}: attack_active does not cover every client")

        # which updates are inside this round's global model
        agg = rec.get("aggregated_clients")
        if agg is None:
            if schema >= 3:
                err(f"{tag}: schema 3 requires `aggregated_clients`")
            agg = names                      # schema 2: detection-only, everyone aggregated
        else:
            agg = sorted(agg)
            mode = rec.get("aggregation")
            fallback = bool(rec.get("aggregation_fallback_all", False))
            detected = set(rec.get("detected_clients", []))
            if not agg or not set(agg) <= set(names) or len(set(agg)) != len(agg):
                err(f"{tag}: aggregated_clients {agg} is empty, has duplicates or "
                    f"contains unknown clients")
                agg = names
            elif mode == AGG_DETECTION_ONLY:
                if agg != names:
                    err(f"{tag}: detection_only round must aggregate every client")
            elif mode == AGG_HYBRID_FILTER:
                expected_agg = names if fallback else sorted(set(names) - detected)
                if agg != expected_agg:
                    err(f"{tag}: hybrid_filter round aggregated {agg}, expected "
                        f"{expected_agg} (detected {sorted(detected)}, "
                        f"fallback_all={fallback})")
                if fallback and detected != set(names):
                    err(f"{tag}: aggregation_fallback_all set but not every client "
                        f"was flagged")
            else:
                err(f"{tag}: unknown aggregation mode {mode!r}")
            if schema >= 3 and cfg_mode in (AGG_DETECTION_ONLY, AGG_HYBRID_FILTER):
                expect_mode = (AGG_HYBRID_FILTER
                               if cfg_mode == AGG_HYBRID_FILTER and i >= cfg_start
                               else AGG_DETECTION_ONLY)
                if mode != expect_mode:
                    err(f"{tag}: round aggregation is {mode!r} but the configuration "
                        f"(mode {cfg_mode!r}, filter_start_round {cfg_start}) implies "
                        f"{expect_mode!r}")
        aggregated_by_round[i] = agg

        cr_rec = rec.get("commit_reveal")
        if cr_rec is None:
            err(f"{tag}: no commit_reveal record")
            continue
        if cr_rec["context"] != context:
            err(f"{tag}: commitment context {cr_rec['context']!r} != expected {context!r}")
        if sorted(cr_rec["commitments"].keys()) != names:
            warnings.append(f"{tag}: commitments missing for "
                            f"{sorted(set(names) - set(cr_rec['commitments']))}")
        digest = cr.commitment_digest(cr_rec["commitments"], i, context)
        if cr_rec.get("commitment_digest") != digest:
            err(f"{tag}: commitment digest does not match the commitment list")
        not_confirmed = [v for v, ok in cr_rec.get("own_commitment_confirmed", {}).items()
                         if not ok]
        if not_confirmed:
            warnings.append(f"{tag}: validators {not_confirmed} did not find their own "
                            f"commitment published unchanged and refused to reveal")
        status, valid = cr.verify_round(
            cr_rec["commitments"], cr_rec["reveals"], names, i, context)
        if status != cr_rec["status"]:
            diff = {v: (cr_rec["status"].get(v), status[v])
                    for v in names if cr_rec["status"].get(v) != status[v]}
            err(f"{tag}: recorded reveal status disagrees with recomputation "
                f"(recorded, recomputed): {diff}")
        if valid != cr_rec["valid_validators"]:
            err(f"{tag}: valid_validators mismatch")
        bad = {v: s for v, s in status.items() if s != cr.STATUS_VALID}
        if bad:
            warnings.append(f"{tag}: {len(bad)} reveal(s) rejected: {bad}")

        # votes must be exactly the valid reveals
        if sorted(rec["votes"].keys()) != sorted(valid):
            err(f"{tag}: `votes` rows are not exactly the valid validators")
        else:
            for v in valid:
                recorded = [rec["votes"][v][c] for c in names]
                if recorded != list(cr_rec["reveals"][v]["votes"]):
                    err(f"{tag}: `votes` for {v} differ from its reveal")

        # independent recomputation of M_t from the revealed votes
        rows = [cr_rec["reveals"][v]["votes"] for v in valid]
        final = stacked_clustering_vote(rows, len(names))
        recomputed = sorted(n for n, x in zip(names, final) if x == 0)
        if recomputed != sorted(set(rec["detected_clients"])):
            err(f"{tag}: recorded detections {sorted(rec['detected_clients'])} != "
                f"recomputed from revealed votes {recomputed}")

        # weight bookkeeping: after = before + mean(updates of the aggregated clients)
        gap = 0.0
        for k in float_keys:
            expect = (_np(rec["global_model_before"][k]).astype(np.float64)
                      + _mean_update(rec, aggregated_by_round[i], k))
            gap = max(gap, _max_rel_err(expect, rec["global_model_after"][k]))
        if gap > rtol:
            err(f"{tag}: global_after != global_before + mean(updates) over the "
                f"aggregated clients (max rel err {gap:.2e} > {rtol:.0e})")

    # ---- model chain ----------------------------------------------------------
    if history:
        g = _state_gap(handoff["theta_0"], history[0]["global_model_before"], float_keys)
        if g > rtol:
            err(f"theta_0 != round 0 global_model_before (rel err {g:.2e})")
        g = _state_gap(handoff["theta_k"], history[-1]["global_model_after"], float_keys)
        if g > rtol:
            err(f"theta_k != last round global_model_after (rel err {g:.2e})")
        for i in range(len(history) - 1):
            g = _state_gap(history[i]["global_model_after"],
                           history[i + 1]["global_model_before"], float_keys)
            if g > rtol:
                err(f"round {i} after != round {i + 1} before (rel err {g:.2e})")

        # theta_k = theta_0 + sum_t mean_{i in A_t} delta_i^t
        if structure_ok and len(aggregated_by_round) == len(history):
            worst = 0.0
            for k in float_keys:
                total = sum(_mean_update(r, aggregated_by_round[t], k)
                            for t, r in enumerate(history))
                expect = _np(handoff["theta_0"][k]).astype(np.float64) + total
                worst = max(worst, _max_rel_err(expect, handoff["theta_k"][k]))
            notes.append(f"theta_k vs theta_0 + sum_t mean(aggregated deltas): "
                         f"rel err {worst:.2e}")
            # float32 rounding accumulates over rounds, so allow a little slack
            if worst > rtol * max(1, len(history)):
                err(f"theta_k != theta_0 + sum_t mean(aggregated deltas) "
                    f"(rel err {worst:.2e})")
        else:
            notes.append("skipped the theta_k identity check: a round has a broken client set")

    # ---- aggregation / initialisation summary -----------------------------------
    n_filtered = sum(1 for t in aggregated_by_round
                     if len(aggregated_by_round[t]) < len(names))
    if cfg_mode:
        notes.append(f"aggregation mode {cfg_mode!r}: {n_filtered} of {len(history)} rounds "
                     f"left at least one client out of FedAvg")
    elif n_filtered:
        notes.append(f"{n_filtered} of {len(history)} rounds left at least one client out of FedAvg")
    init = handoff.get("init") or {}
    if init:
        notes.append(f"initialisation: {init.get('mode')}")
        if init.get("mode") == "warm_central_pretrain" and not init.get("checkpoint_sha256"):
            warnings.append("warm-start run without a recorded checkpoint hash")
    if init_checkpoint is not None:
        ref = init_checkpoint["state_dict"] if "state_dict" in init_checkpoint else init_checkpoint
        t0 = handoff["theta_0"]
        if set(t0) != set(ref):
            err("theta_0 and the init checkpoint have different keys")
        else:
            bad = [k for k in ref if not np.array_equal(_np(t0[k]), _np(ref[k]))]
            if bad:
                err(f"theta_0 differs from the init checkpoint in {len(bad)} tensors, "
                    f"e.g. {bad[:3]}")
            else:
                notes.append("theta_0 is exactly the init checkpoint")

    # ---- final M and counts -----------------------------------------------------
    rule = handoff["final_M_rule"]
    expected_m = select_final_m(history, rule["rule"], rule["tau"])
    if sorted(handoff["final_M"]) != sorted(expected_m):
        err(f"final_M {sorted(handoff['final_M'])} != recomputed {expected_m} "
            f"for rule {rule['rule']} tau {rule['tau']}")
    if handoff["detection_counts"] != detection_counts(history):
        err("detection_counts do not match the per-round detections")
    if rule.get("rounds") != len(history):
        err("final_M_rule.rounds != number of rounds")

    # ---- partitions and test split -------------------------------------------------
    parts = handoff["client_train_indices"]
    if not isinstance(parts, dict) or sorted(parts.keys()) != names:
        err("client_train_indices must have one entry per client")
    else:
        flat = [i for n in names for i in parts[n]]
        partition_type = config.get("partition", "iid")
        samples_per_client = config.get("samples_per_client")
        
        # 1. Total dataset / partition size check
        expected_total = config.get("total_train_samples")
        if partition_type == "dirichlet":
            expected_total = NUM_TRAIN_IMAGES      # the Dirichlet split uses every training image
        else:
            expected_total = samples_per_client * n_clients if samples_per_client else NUM_TRAIN_IMAGES
        if len(flat) != expected_total:
            err(f"total partitioned samples ({len(flat)}) != expected total ({expected_total})")

        # 2. Per-client size checks based on partition rule
        if partition_type == "iid":
            if samples_per_client and any(len(parts[n]) != samples_per_client for n in names):
                err("a client partition has the wrong size for IID mode")
        elif partition_type == "dirichlet":
            if any(len(parts[n]) == 0 for n in names):
                err("a client partition has 0 samples under Dirichlet distribution")

        # 3. Disjointness and range checks
        if len(set(flat)) != len(flat):
            err("client partitions overlap")
        if flat and (min(flat) < 0 or max(flat) >= NUM_TRAIN_IMAGES):
            err("client partition index out of range")

    split = handoff["test_split"]
    kd, ev = split["kd_indices"], split["eval_indices"]
    if len(kd) != config["kd_reference_size"]:
        err(f"kd split has {len(kd)} images, expected {config['kd_reference_size']}")
    if set(kd) & set(ev):
        err("KD and evaluation test splits overlap")
    if set(kd) | set(ev) != set(range(NUM_TEST_IMAGES)):
        err(f"KD + evaluation splits do not cover range [0, {NUM_TEST_IMAGES}) exactly")

    return {"errors": errors, "warnings": warnings, "notes": notes}


def load_handoff(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("handoff")
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--init-checkpoint", default=None,
                        help="warm-start checkpoint that theta_0 must equal exactly")
    args = parser.parse_args()

    ckpt = None
    if args.init_checkpoint:
        import torch
        ckpt = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
    result = validate(load_handoff(args.handoff), rtol=args.rtol, init_checkpoint=ckpt)
    for level in ("notes", "warnings", "errors"):
        for message in result[level]:
            print(f"{level[:-1].upper():8s} {message}")
    if result["errors"]:
        print(f"\nFAILED: {len(result['errors'])} error(s)")
        sys.exit(1)
    print("\nPASSED: handoff is internally consistent")


if __name__ == "__main__":
    main()
