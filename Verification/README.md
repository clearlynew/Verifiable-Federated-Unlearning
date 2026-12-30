# Verification stage: recovery check, commit-reveal vote and the tau loop

Runs everything that comes after training: unlearn, let the remaining clients check the result, hold a
commit-reveal vote, and if the vote finds a residual backdoor, lower tau, widen `M` and try again.

| File | What it does |
|---|---|
| `verification_vote.py` | three-way vote (clean / residual / inconclusive), commit-reveal, tally, audit |
| `remediation.py` | the tau loop |
| `verifiers.py` | who verifies, on which images, and the two checks (trigger recovery, known trigger) |
| `run_pipeline.py` | command line for the whole stage |
| `pipeline_trial_kaggle.ipynb` | Kaggle trial of the whole stage on development handoffs, with controls |
| `threshold_test_kaggle.ipynb` | Kaggle test that chose the threshold, the gap and the number of verifiers |
| `RESULTS.md`, `results/` | development results and their raw numbers |
| `FROZEN_SETTINGS.md` | settings for the final test and why they were chosen |
| `test_verification.py` | tests; no CIFAR-10 download needed |

It uses `CrowdGuard/` and `Unlearning/` unchanged, so the three folders must stay side by side. BAERASER's code is
imported from a separate checkout of `baeraser-branch` and never modified. If its normalization differs from
CrowdGuard's, the pipeline refuses to run.

## Rules (project decisions, fixed before the final test)

| Rule | Value |
|---|---|
| Verdict of one verifier | residual if ASR >= 0.60 and >= clean model + 0.10; clean if ASR < 0.60; otherwise inconclusive |
| Tally | more than half of the verifiers must give a clear vote; then the majority wins; a tie is inconclusive |
| Verifiers | clients not in `M`, each on 1,000 of its own images; all of them, or `--num_verifiers` drawn from the model's hash |
| Tau steps | 0.5, 0.4, 0.3; a step that leaves `M` unchanged is skipped |
| Vote says residual | next tau step; after the last one, the preset `--kd_retries` (none by default) |
| Vote is inconclusive | stop, not accepted |

## Results

`accepted` (no trigger recovered under this protocol; not a proof that there is no backdoor), `unresolved` (a residual
backdoor is still found after the last step) or `inconclusive`.

A result counts as a protocol result only if `valid_protocol_result` is true, meaning the full trigger search was used. The
`known_trigger` check uses the ground-truth trigger, so it is for development and offline comparison only.

## Checking a vote afterwards

`run_pipeline.audit_report(report, theta_u)` rechecks a saved `pipeline_report.json`: hashes, reveals, tally, the released
model, and whether exactly the right clients voted. The list of voters is recomputed from the model hash, `M` and the
protocol, so a server that leaves out a client before the vote is noticed. `M` itself is taken from the report.

## Limitations

- **Partial backdoors are missed.** Detection is not dependable below about 65% true ASR, and both unlearned models that
  still had a backdoor (17.7% and 25.8%) were accepted. See [RESULTS.md](RESULTS.md).
- A known-clean reference model is needed. Here it is the clean run of the same seed; a real deployment may not have one.
- Single-process simulation: no network, no signatures, and dishonest verifiers are only outvoted, not prevented.
- An attacker missing from `M` is still an eligible verifier (`--dishonest_missed` simulates one that always votes clean).
- The ASR each verifier reports is recorded but not part of its commitment; only the vote is binding.
- Lowering tau cannot help if `M` is already complete and the backdoor survived the KD repair.
