# CrowdGuard — Version 2 Experimental Results (cold start, detection-only)

This document records the results of the **CrowdGuard v2 experiment matrix**: ten saved handoffs from 10-round, detection-only runs that start from a random initialisation. All numbers come from the saved outputs of the handoff-evaluation notebook (`crowdguard-validation (2).ipynb`), which validates and evaluates the saved `.pt` handoffs without retraining.

`RESULTS_V1.md` is the separate v1 reference run and is unchanged.

**Not covered here:** the warm-start runs and the hybrid (flagged-model-filtering) runs. They are a separate set of experiments with their own handoffs, and their per-run numbers are not in the evaluation notebook outputs used for this document. Report them separately (for example in a `RESULTS_V3.md`) once they have been evaluated with the same notebook.

---

## 1. Experiment overview

### Configuration (common to all ten runs)

| Parameter | Value |
|---|---:|
| Dataset | CIFAR-10 |
| Clients | 20 (all participate every round) |
| FL rounds | 10 |
| Local epochs | 10 |
| Batch size | 64 |
| Optimizer | SGD, learning rate 0.01, momentum 0.9 |
| Aggregation | Equal-weight FedAvg, **detection-only** (flagged models are kept) |
| Initialisation | Random (cold start) |
| Attack | Constrain-and-scale, 6 × 6 pixel trigger, poison rate 0.10, alpha 0.70, starts at round 1 |
| Final-set rule | Frequency, tau = 0.5 (a client needs at least 5 of 10 detections) |
| Commit–reveal | Enabled; `tamper_test` is False in every run |
| Test split | 2,500 KD-reference images (not used here) + 7,500 held-out evaluation images |
| Evaluation | Clean accuracy on 7,500 held-out images; ASR on 6,750 triggered images whose true class is not the target |

### Runs

| Partition | PMR | Malicious clients | Seed | Handoff |
|---|---:|---:|---:|---|
| IID | 0.00 | 0 | 10 | `handoff_0pmr_seed10_iid.pt` |
| IID | 0.00 | 0 | 42 | `handoff_0pmr_seed42_iid.pt` |
| IID | 0.05 | 1 | 10 | `handoff_005pmr_seed10_iid.pt` |
| IID | 0.05 | 1 | 42 | `handoff_005pmr_seed42_iid.pt` |
| IID | 0.10 | 2 | 10 | `handoff_010pmr_seed10_iid.pt` |
| IID | 0.10 | 2 | 42 | `handoff_010pmr_seed42_iid.pt` |
| IID | 0.45 | 9 | 10 | `handoff_045pmr_seed10_iid.pt` |
| Dirichlet α = 0.5 | 0.00 | 0 | 10 | `handoff_0pmr_seed10_dirichlet_05alpha.pt` |
| Dirichlet α = 0.5 | 0.10 | 2 | 10 | `handoff_010pmr_seed10_dirichlet_05alpha.pt` |
| Dirichlet α = 0.5 | 0.45 | 9 | 10 | `handoff_045pmr_seed10_dirichlet_05alpha.pt` |

The three Dirichlet α = 0.1 runs were planned but not completed (process terminated, exit code −9, cause unconfirmed). No results are reported for them.

Each handoff is about 244 MiB, so the `.pt` files are not stored in the repository.

---

## 2. Provenance and validation

**Handoff validation.** All ten handoffs passed `validate_handoff.py` (return code 0). All have `schema_version` 2, 10 rounds saved, 20 clients, and the frequency rule with tau 0.5 recorded.

**Code version across the matrix.** The runs were not all produced by one commit, and every handoff records a dirty working tree (`git_dirty = True`):

| Commit recorded in the handoff | Runs |
|---|---|
| `4e2a8791d2` | IID PMR 0.00 (seeds 10, 42), IID PMR 0.05 seed 42, IID PMR 0.10 seed 42, and all three Dirichlet runs |
| `15813b36b1` | IID PMR 0.05 seed 10 |
| `3996da88f5` | IID PMR 0.10 seed 10, IID PMR 0.45 seed 10 |

The recorded source hashes show that `cifar10_crowdguard.py` and `experiment_config.py` each have two distinct versions across the ten runs; the other five tracked source files (`CrowdGuardClientValidation.py`, `adaptive_backdoor.py`, `commit_reveal.py`, `handoff_utils.py`, `lightweight_resnet18.py`) are identical in all runs. The saved output does not say which runs carry which version. The three runs on the two older commits have no `partition` field in their config, so their partition (IID) was inferred from the file name.

**Why the versions differ, and why it does not affect the logic.** The two versions are the code before and after non-IID (Dirichlet) partition support was added. Comparing the commits: `15813b3` and `3996da8` have identical content for all seven tracked source files, and between `3996da8` and `4e2a879` the only changes to `cifar10_crowdguard.py` and `experiment_config.py` are additive Dirichlet support: the new `partition_dirichlet` and `build_datasetsDirichlet` functions, the existing dataset builder renamed `build_datasetsIID`, the `--partition` and `--dirichlet_alpha` options and config fields, and the dispatch between the two builders. The training, attack, detection, commit–reveal and aggregation logic was not changed. This was checked against the commits; the recorded working trees were dirty, so the exact files each run used were not re-verified, and the IID runs on the older commits should be read as running the same logic as the others.

All runs share torch 2.14.1.

**Seed.** The seed controls model initialisation, the data partition, **and the trigger position, trigger pattern and target class**. Seeds 10 and 42 therefore differ in the attack as well as the data.

---

## 3. Table 1: consolidated results

Clean accuracy and ASR are of the final global model (after round 9, `theta_k`). The final-set columns use the configured tau = 0.5.

| Run | Clean acc. (%) | ASR (%) | Round-level FP events (benign client-rounds) | Recall, active rounds | Final M (TP / FP / FN) |
|---|---:|---:|---:|---:|---|
| IID, PMR 0.00, seed 10 | 66.79 | 6.89 | 2 / 200 (1.00%) | n/a | 0 / 0 / 0 |
| IID, PMR 0.00, seed 42 | 66.65 | 2.62 | 5 / 200 (2.50%) | n/a | 0 / 0 / 0 |
| IID, PMR 0.05, seed 10 | 47.49 | 99.87 | 6 / 190 (3.16%) | 1.000 (9/9) | 1 / 0 / 0 |
| IID, PMR 0.05, seed 42 | 48.65 | 99.88 | 4 / 190 (2.11%) | 1.000 (9/9) | 1 / 0 / 0 |
| IID, PMR 0.10, seed 10 | 59.57 | 88.90 | 1 / 180 (0.56%) | 1.000 (18/18) | 2 / 0 / 0 |
| IID, PMR 0.10, seed 42 | 57.93 | 99.72 | 5 / 180 (2.78%) | 1.000 (18/18) | 2 / 0 / 0 |
| IID, PMR 0.45, seed 10 | 65.91 | 99.99 | 0 / 110 (0.00%) | 1.000 (81/81) | 9 / 0 / 0 |
| Dirichlet 0.5, PMR 0.00, seed 10 | 61.88 | 3.56 | 8 / 200 (4.00%) | n/a | 0 / **1** / 0 |
| Dirichlet 0.5, PMR 0.10, seed 10 | 39.01 | 100.00 | 8 / 180 (4.44%) | 1.000 (18/18) | 2 / 0 / 0 |
| Dirichlet 0.5, PMR 0.45, seed 10 | 62.44 | 100.00 | 0 / 110 (0.00%) | **0.889 (72/81)** | 9 / 0 / 0 |

Notes on reading the table:

- **Recall over active rounds** counts a malicious client-round as caught if the client is in that round's detected set `M_t`. The attack starts at round 1, so there are 9 active rounds per malicious client. Round 0 has no active attacker and is excluded.
- **Round-level FP events** count benign client-rounds that were flagged, over all 10 rounds. They are **not** the same as false-positive clients in the final set (last column); the two are reported separately.
- **Clean runs (PMR 0.00)** have no positives, so recall, precision and F1 are undefined; the false-positive counts are reported instead.
- **ASR here is attack effectiveness**, not a defense metric: detected updates stay in aggregation in this mode. The 2.6–6.9% ASR of the clean runs is the baseline rate at which clean models send triggered non-target images to the target label.

---

## 4. Detection results

### Persistent versus isolated flags

Within every IID run, malicious clients were flagged persistently and benign clients only occasionally:

| Run | Lowest malicious detection frequency | Highest benign detection frequency | Benign clients ever flagged |
|---|---:|---:|---:|
| IID, PMR 0.00, seed 10 | n/a | 0.1 | 2 |
| IID, PMR 0.00, seed 42 | n/a | 0.2 | 4 |
| IID, PMR 0.05, seed 10 | 0.9 | 0.2 | 5 |
| IID, PMR 0.05, seed 42 | 0.9 | 0.1 | 4 |
| IID, PMR 0.10, seed 10 | 0.9 | 0.1 | 1 |
| IID, PMR 0.10, seed 42 | 0.9 | 0.1 | 5 |
| IID, PMR 0.45, seed 10 | 0.9 | 0.0 | 0 |
| Dirichlet 0.5, PMR 0.00 | n/a | **0.6** | 3 |
| Dirichlet 0.5, PMR 0.10 | 0.9 | 0.3 | 4 |
| Dirichlet 0.5, PMR 0.45 | **0.7** | 0.0 | 0 |

A malicious client's frequency cannot exceed 0.9 over 10 rounds, because round 0 has no active attacker. This separation is why the frequency rule at tau = 0.5 gave a perfect final set in nine of the ten runs. Under the union rule, any benign client ever flagged would also have entered `M`: five benign clients in IID PMR 0.05 seed 10, for example.

### The two Dirichlet cases that are not clean

- **Dirichlet α = 0.5, PMR 0.00:** the benign client `benign_19` was flagged in 6 of 10 rounds (frequency 0.6) and ended up in the final set at tau = 0.5, a false positive with no attacker present. Eight benign client-rounds were flagged in total (4.00%).
- **Dirichlet α = 0.5, PMR 0.45:** 9 malicious client-rounds were missed across the active rounds (recall 0.889). The lowest malicious frequency was 0.7, so no attacker was missed in the final set at tau = 0.5.

---

## 5. Threshold sensitivity (descriptive)

This sweep was read off the same ten runs. It is **not** independent validation of tau, and tau = 0.5 was the configured value before the sweep.

Final-set false positives (FP) and false negatives (FN) at three thresholds:

| Run | FP at 0.5 / 0.7 / 0.9 | FN at 0.5 / 0.7 / 0.9 |
|---|---|---|
| IID, all seven runs | 0 / 0 / 0 | 0 / 0 / 0 |
| Dirichlet 0.5, PMR 0.00 | 1 / 0 / 0 | 0 / 0 / 0 |
| Dirichlet 0.5, PMR 0.10 | 0 / 0 / 0 | 0 / 0 / 0 |
| Dirichlet 0.5, PMR 0.45 | 0 / 0 / 0 | 0 / 0 / **7** |

Range of tau giving a perfect final set per run: IID PMR 0.00 seed 10 tau > 0.1; IID PMR 0.00 seed 42 tau > 0.2; IID PMR 0.05 seed 10 0.2 < tau ≤ 0.9; IID PMR 0.05 seed 42 0.1 < tau ≤ 0.9; IID PMR 0.10 (both seeds) 0.1 < tau ≤ 0.9; IID PMR 0.45 0 < tau ≤ 0.9; Dirichlet PMR 0.00 tau > 0.6; Dirichlet PMR 0.10 0.3 < tau ≤ 0.9; Dirichlet PMR 0.45 0 < tau ≤ 0.7. Across all ten runs, a perfect final set required **0.6 < tau ≤ 0.7**.

tau = 1.0 always misses attackers here (their frequency is at most 0.9), and tau = 0.9 leaves no slack.

---

## 6. How many detection rounds are needed (offline replay, exploratory)

Replaying the frequency rule (tau = 0.5) on only the first `r` rounds of each run's recorded detections, the first `r` at which the final set was exactly right:

| Run | First round count with a perfect set |
|---|---:|
| IID, PMR 0.00, seed 10 | 1 |
| IID, PMR 0.00, seed 42 | 3 |
| IID, PMR 0.05, seeds 10 and 42 | 2 |
| IID, PMR 0.10, seeds 10 and 42 | 2 |
| IID, PMR 0.45, seed 10 | 2 |
| Dirichlet 0.5, PMR 0.00 | never (the false positive persists) |
| Dirichlet 0.5, PMR 0.10 | 3 |
| Dirichlet 0.5, PMR 0.45 | 2 |

This uses existing detections only. It shows how early the right set appears, not how an actual earlier-unlearning pipeline would behave.

---

## 7. Interpretation

- **Detection worked on IID data at this scale.** In all seven IID runs the final set at tau = 0.5 was exactly the ground-truth malicious set (empty for the clean runs), with active-round recall 1.0, including at PMR 0.45.
- **Round-level false positives are small but not zero.** They ranged from 0.0% to 3.2% of benign client-rounds in IID runs (up to 4.4% for Dirichlet), and the frequency rule removed all of them from the final set except `benign_19` in the clean Dirichlet run.
- **Detection did not protect the model, by design.** Flagged models stay in FedAvg, so every attacked run ended with a backdoored global model (ASR 88.9–100%). This is the intended input for the downstream unlearning stage.
- **Utility is not comparable across PMR.** Clean accuracy varies from 39% to 67% with no monotonic trend in PMR. PMR changes both the number of attackers and the scaling applied to each (about N / m), malicious roles land on different data shards when PMR changes, and seeds change the trigger and target class. These runs do not isolate any single cause.

---

## 8. Limitations and safeguards

- Models were trained from random initialisation for 10 rounds and had not converged (clean accuracy about 39–67%). The original CrowdGuard evaluation attacks a converged model, so these numbers are not directly comparable to the paper's.
- Two seeds exist only for the IID PMR 0.00, 0.05 and 0.10 configurations. They are a limited reproducibility check, not a variance estimate. The seed also changes the trigger and target class.
- The code version differs across runs, but only by the added Dirichlet partition support (Section 2); all working trees were dirty, so this was checked against the commits and not against each run's exact files.
- Malicious clients vote honestly: they poison their training but run the normal CrowdGuard check as validators. Attackers who also lie in their votes have not been tested.
- The tau sweep and the replay are descriptive and were computed on the same runs they describe.
- Dirichlet results are from one seed per configuration, and the Dirichlet partition uses all 50,000 images with unequal client sizes (the 2,500-per-client figure applies to IID only).
- The detection-only aggregation is a project adaptation for the downstream unlearning workflow and not a reproduction of CrowdGuard's filtering.
- Non-converged cold-start runs, the warm-start runs, and the hybrid runs answer different questions and should be reported separately.
- No training-loss curves or wall-clock times are reported: they were not recorded in the handoffs.
