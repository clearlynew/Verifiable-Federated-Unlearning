#!/usr/bin/env python
"""Run the pipeline after training: unlearn -> verify -> vote -> (lower tau and repeat).

    # development, minutes, uses the ground-truth trigger (offline stand-in, not the protocol):
    python run_pipeline.py HANDOFF.pt --clean_model CLEAN.pt --check known_trigger --out_dir runs/dev

    # the real protocol (needs a checkout of baeraser-branch with CrowdGuard's normalization):
    python run_pipeline.py HANDOFF.pt --clean_model CLEAN.pt --check recovery --baeraser_root ../../baeraser-checkout \
        --num_verifiers 5 --baseline_cache clean_baselines.json --out_dir runs/real

CLEAN.pt is a model that was never backdoored: a clean handoff (its theta_k is used), a warm checkpoint or a
state_dict.  It should have about the same accuracy as the unlearned model.

Writes <out_dir>/pipeline_report.json and <out_dir>/theta_U.pt.  The report's "offline_evaluation" and
"ground truth" parts use information no participant has; nothing in them influences the loop.
"""

import argparse
import json
import os
import time

import torch

from handoff_import import is_delayed_enforcement
from remediation import ACCEPTED, DEFAULT_TAUS, remediate
from verification_vote import CLEAN, audit, hold_vote, make_context, state_digest
from verifiers import BaselineCache, ClientData, KnownTriggerCheck, RecoveryCheck, choose_verifiers, load_model, make_aliases

import wu_unlearning as wu


def load_clean_state(path):
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if "round_history" in obj:
        if obj.get("ground_truth_malicious_clients"):
            raise ValueError(f"{path} is a handoff with attackers; the clean model must come from a clean run")
        return obj["theta_k"]
    for key in ("state_dict", "model_state_dict"):
        if key in obj:
            return obj[key]
    return obj


def expected_verifiers(aliases, M, num_verifiers, model_sha256):
    """The aliases that have to vote on this model: drawn by its hash from the clients outside M."""
    return choose_verifiers([a for n, a in aliases.items() if n not in M], num_verifiers, model_sha256)


def audit_report(report, theta_u=None):
    """Recheck every vote of a saved pipeline_report.json, including who had to vote.  Returns a list of problems.

    The list of voters is recomputed from the model hash, M and the protocol, so a dropped or added voter shows up.
    Pass the released theta_U to check that the last vote was about that model.  M itself is taken from the report.
    """
    aliases, protocol, problems = report["ground_truth_offline"]["aliases"], report["protocol"], []
    for step in report["steps"]:
        sha = step["theta_u_sha256"]
        voters = expected_verifiers(aliases, step["M"], protocol["num_verifiers"], sha)
        problems += [f"step {step['step']}: {p}" for p in audit(step["vote"], sha, protocol, voters)]
    if theta_u is not None and state_digest(theta_u) != report["steps"][-1]["theta_u_sha256"]:
        problems.append("the released model is not the one that was voted on")
    return problems


def run(handoff, clean_state, check, client_data, kd_images, *, taus=DEFAULT_TAUS, kd_retries=(), num_verifiers=None,
        min_conclusive=0.5, dishonest_missed=False, cache=None, device="cpu", kd_params=None, evaluate=None, log=print):
    """The pipeline on loaded inputs.  `evaluate(states)` adds offline metrics per step.  Returns (report, theta_U)."""
    names = sorted(handoff["round_history"][0]["updates"])
    truth = set(handoff.get("ground_truth_malicious_clients", []))
    aliases = make_aliases(names, state_digest(handoff["theta_0"]))
    by_alias = {a: n for n, a in aliases.items()}
    cache = cache or BaselineCache()
    protocol = {"check": check.settings, "min_conclusive": min_conclusive, "num_verifiers": num_verifiers,
                "clean_model_sha256": state_digest(clean_state)}
    extra = []                                                      # per step: evidence and offline numbers

    def unlearn(M, kd):
        t0 = time.time()
        log(f"\n[step {len(extra)}] unlearning {len(M)} client(s)" + (f", KD settings {kd}" if kd else ""))
        out = wu.unlearn(handoff, M, kd_images, device=device, **{**(kd_params or {}), **kd})
        entry = {"unlearning_seconds": round(time.time() - t0, 2), "unlearning": out["info"]}
        if evaluate:
            states = {"before": out["theta_k"], "after_subtraction": out["theta_sub"], "after_kd": out["theta_u"]}
            entry["offline_evaluation"] = evaluate(states)
            m = entry["offline_evaluation"]["after_kd"]
            log(f"          offline: clean accuracy {m['clean_accuracy']:.4f}, true-trigger ASR {m['asr']:.4f}")
        entry["offline_M_vs_truth"] = {"tp": len(set(M) & truth), "fp": len(set(M) - truth), "fn": len(truth - set(M))}
        extra.append(entry)
        return out["theta_u"]

    def verify(theta_u, M, step):
        t0 = time.time()
        sha = state_digest(theta_u)
        chosen = choose_verifiers([aliases[n] for n in names if n not in M], num_verifiers, sha)
        model, votes, evidence = load_model(theta_u, device), {}, {}
        for alias in chosen:
            name = by_alias[alias]
            if dishonest_missed and name in truth:
                votes[alias], evidence[alias] = CLEAN, {"simulated": "missed attacker, always votes clean"}
            else:
                x, y = client_data.get(name, alias)
                base = cache.get(check, clean_state, x, y, device)
                votes[alias], evidence[alias] = check.vote(model, x, y, base, device)
                evidence[alias]["clean_model_max_asr"] = base["max_asr"]
            log(f"          {alias}: {votes[alias]}"
                + (f" (ASR {evidence[alias]['max_asr']:.3f}, clean model {evidence[alias]['clean_model_max_asr']:.3f})"
                   if "max_asr" in evidence[alias] else " (simulated)"))
        record = hold_vote(votes, step, make_context(sha, protocol), min_conclusive)
        problems = audit(record, sha, protocol, expected_verifiers(aliases, M, num_verifiers, sha))
        if problems:
            raise RuntimeError(f"vote record failed its audit: {problems}")
        extra[-1].update(evidence=evidence, verification_seconds=round(time.time() - t0, 2), theta_u_sha256=sha)
        log(f"          tally: {record['tally']['counts']} -> {record['tally']['outcome']}")
        return record

    result = remediate(handoff["round_history"], unlearn, verify, taus, kd_retries)
    theta_u = result.pop("theta_u")
    for step, entry in zip(result["steps"], extra):
        step.update(entry)
    config = handoff.get("config", {})
    report = {"stage": "vfu_pipeline", "valid_protocol_result": bool(check.valid_protocol_result), "protocol": protocol,
              "handoff": {k: config.get(k) for k in ("pmr", "seed", "partition", "aggregation_mode", "filter_start_round")},
              "simulated_dishonest_missed_attackers": dishonest_missed, "taus": list(taus), "kd_retries": list(kd_retries),
              **result, "ground_truth_offline": {"malicious": sorted(truth), "aliases": aliases}}
    log(f"\nRESULT: {result['status']} after {len(result['steps'])} step(s)"
        + (f"; tau steps skipped because M did not change: {result['skipped_taus']}" if result["skipped_taus"] else ""))
    if result["status"] == ACCEPTED:
        log("accepted means: no trigger recovered under this protocol.  It is not a proof that no backdoor exists.")
    if not check.valid_protocol_result:
        log("NOT a protocol result: " + ("a restricted debug search" if check.name == "trigger_recovery"
                                         else "the check used the ground-truth trigger"))
    return report, theta_u


def pair(text):
    u, v = text.split(",")
    return int(u), int(v)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("handoff")
    p.add_argument("--clean_model", required=True)
    p.add_argument("--check", choices=("recovery", "known_trigger"), default="recovery")
    p.add_argument("--baeraser_root", help="folder of a baeraser-branch checkout (for --check recovery)")
    p.add_argument("--data_root", default="./data")
    p.add_argument("--out_dir", default="pipeline_runs/run")
    p.add_argument("--taus", type=float, nargs="+", default=list(DEFAULT_TAUS))
    p.add_argument("--kd_retries", type=json.loads, default=[], metavar="JSON",
                   help='KD settings to try if the lowest tau still fails, e.g. "[{\\"temperature\\": 2}]"; fix them in advance')
    p.add_argument("--num_verifiers", type=int, default=None, help="default: every client not in M")
    p.add_argument("--images_per_client", type=int, default=1000)
    p.add_argument("--min_conclusive", type=float, default=0.5)
    p.add_argument("--tau_asr", type=float, default=0.60)
    p.add_argument("--delta", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=0, help="seed of the trigger search")
    p.add_argument("--baseline_cache", help="JSON file that keeps the clean-model results between runs")
    p.add_argument("--dishonest_missed", action="store_true",
                   help="simulation: attackers missing from M verify too and always vote clean")
    p.add_argument("--debug_locations", type=pair, nargs="+", metavar="U,V", help="restricted search, not a protocol result")
    p.add_argument("--debug_labels", type=int, nargs="+", help="restricted search, not a protocol result")
    p.add_argument("--allow_test_handoff", action="store_true",
                   help="permit a delayed-enforcement handoff (reserved rows 10/11); only once every setting is frozen")
    for name, kind, default in (("temperature", float, 4.0), ("epochs", int, 40), ("lr", float, 0.01), ("momentum", float, 0.9),
                                ("batch_size", int, 64), ("holdout", int, 250), ("kd_seed", int, 0)):
        p.add_argument(f"--{name}", type=kind, default=default)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    handoff = wu.load_handoff(args.handoff)
    if is_delayed_enforcement(handoff) and not args.allow_test_handoff:
        p.error("this is a delayed-enforcement handoff (rows 10/11), reserved for the final test; "
                "pass --allow_test_handoff only once every setting is frozen")
    if args.check == "recovery":
        if not args.baeraser_root:
            p.error("--check recovery needs --baeraser_root")
        check = RecoveryCheck(args.baeraser_root, args.tau_asr, args.delta, args.seed, args.debug_locations, args.debug_labels)
    else:
        check = KnownTriggerCheck(handoff["trigger"], args.tau_asr, args.delta)
    os.makedirs(args.out_dir, exist_ok=True)

    def evaluate(states):
        return wu.evaluate_states(handoff, states, args.data_root, args.device)

    report, theta_u = run(
        handoff, load_clean_state(args.clean_model), check,
        ClientData(handoff["client_train_indices"], args.data_root, args.images_per_client),
        wu.load_kd_images(handoff, args.data_root), taus=args.taus, kd_retries=args.kd_retries,
        num_verifiers=args.num_verifiers, min_conclusive=args.min_conclusive, dishonest_missed=args.dishonest_missed,
        cache=BaselineCache(args.baseline_cache), device=args.device, evaluate=evaluate,
        kd_params=dict(temperature=args.temperature, epochs=args.epochs, lr=args.lr, momentum=args.momentum,
                       batch_size=args.batch_size, holdout=args.holdout, seed=args.kd_seed))
    report["handoff"]["file"] = os.path.basename(args.handoff)
    report["arguments"] = vars(args)
    with open(os.path.join(args.out_dir, "pipeline_report.json"), "w") as handle:
        json.dump(report, handle, indent=2)
    wu.save_checkpoint(os.path.join(args.out_dir, "theta_U.pt"), theta_u,
                       {"stage": "vfu_pipeline", "status": report["status"], "M": report["M"],
                        "valid_protocol_result": report["valid_protocol_result"]})
    print(f"saved {args.out_dir}")


if __name__ == "__main__":
    main()
