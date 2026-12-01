# CrowdGuard — Version 3 Experimental Results (warm start, hybrid filtering)

This document records the v3 runs: a clean central warm start, CrowdGuard detection in every round, and **hybrid filtering** (clients flagged in a round are left out of that round's FedAvg). It covers the hybrid sweep over PMR 0, 0.05, 0.10 and 0.45 with two seeds, and two delayed-enforcement runs that give the downstream stages a backdoored model.

`RESULTS_V1.md` and `RESULTS_V2.md` are the earlier detection-only runs from a random initialisation and are unchanged. The earlier warm detection-only runs are not reported here; they only motivate filtering.

**Not covered:** unlearning (Wu et al.), trigger recovery and verification (BAERASER), and the verification commit–reveal. These are separate stages.

**Source of the numbers.** Every number below comes from the evaluation printout (`evaluate_handoff.py`) of the corresponding Kaggle version: per-round detection and the clean accuracy and ASR of the starting model and of every round's global model, on the 7,500 held-out test images. The provenance of every run (code commit, checkpoint hash, finish time) is in Section 1, taken from each run's `v2_run_metadata.json`.

---

## 1. Setup

| Setting | Value |
|---|---|
| Dataset | CIFAR-10, 20 logical clients, IID partition, 2,500 samples per client |
| Rounds, local epochs, batch size, learning rate | 10, 10, 64, 0.01 (SGD, momentum 0.9) |
| Attack | Constrain-and-scale, 6 × 6 pixel trigger, poison rate 0.10, alpha 0.70, starts at round 1 (round 0 has no active attacker) |
| Detection | CrowdGuard HLBIM and stacked clustering, with commit–reveal on the votes |
| Final set M | Frequency rule, tau = 0.5 (flagged in at least 5 of 10 rounds) |
| Starting model | Clean central warm start, one checkpoint per seed, `CrowdGuard/warm_ckpts/` (40 epochs on the CIFAR-10 training set) |
| Evaluation | Clean accuracy and ASR on the 7,500 held-out test images; ASR excludes images already of the target class |

| Seed | Warm checkpoint | SHA-256 | Starting model on the held-out images: clean acc / ASR |
|---:|---|---|---|
| 10 | `warm_seed10.pt` | `84c0444163deb9e17b634da881de03076bdefb4fea9d33efe160e2c1bbdb6a97` | 0.8823 / 1.39% |
| 42 | `warm_seed42.pt` | `3c700f659df9988ac349ebb9a0928c589feff8225202776f4c8223b07ac8714c` | 0.8796 / 3.23% |

### Provenance

All ten runs used one code version: commit `d3f37516567575eb39bb708d7a7eb56da8414e5f` on `crowdguard-branch` (cloned at the branch head, no pinned commit), Python 3.10.22, handoff schema 3, warm start (`init: warm_central_pretrain`). No Python file has changed since that commit; later commits only touch documents and notebooks. The checkpoint hashes recorded in the run metadata are identical to the SHA-256 of the files committed in `CrowdGuard/warm_ckpts/`, and every run of a seed used the same file. Unlike the v2 matrix, there is a single code version across the whole set.

| Row | Run | Metadata written (UTC) |
|---:|---|---|
| 8 | `hybrid-filter-from0_pmr0.05_seed10_iid` | 2026-11-27 09:40 |
| 9 | `hybrid-filter-from0_pmr0.45_seed10_iid` | 2026-11-27 09:37 |
| 10 | `hybrid-filter-from3_pmr0.05_seed10_iid` | 2026-11-27 14:44 |
| 11 | `hybrid-filter-from3_pmr0.45_seed10_iid` | 2026-11-27 14:38 |
| 12 | `hybrid-filter-from0_pmr0.0_seed10_iid` | 2026-12-01 10:25 |
| 13 | `hybrid-filter-from0_pmr0.1_seed10_iid` | 2026-11-27 09:31 |
| 14 | `hybrid-filter-from0_pmr0.0_seed42_iid` | 2026-11-27 09:37 |
| 15 | `hybrid-filter-from0_pmr0.05_seed42_iid` | 2026-11-27 19:52 |
| 16 | `hybrid-filter-from0_pmr0.1_seed42_iid` | 2026-11-27 14:36 |
| 17 | `hybrid-filter-from0_pmr0.45_seed42_iid` | 2026-11-27 14:34 |

The starting model's ASR is the baseline rate at which a clean model sends triggered non-target images to the target label. The seed also sets the trigger position, pattern and target class, so the two seeds differ in the attack as well as in the data.

---

## 2. Hybrid filtering from round 0

Detection and filtering run in every round (`--aggregation_mode hybrid_filter`). Final clean accuracy and ASR are those of the final global model (after round 9).

| Row | PMR | Seed | Final M at tau 0.5 (TP / FP / FN) | Attacker recall, active rounds | Benign flags (rate) | Clean acc (change vs start) | Final ASR | Peak ASR |
|---:|---:|---:|---|---:|---:|---|---:|---:|
| 12 | 0.00 | 10 | 0 / 0 / 0 | n/a | 2 / 200 (1.0%) | 0.8772 (−0.5 pts) | 2.3% | 2.9% |
| 8 | 0.05 | 10 | 1 / 0 / 0 | 9 / 9 | 12 / 190 (6.3%) | 0.8741 (−0.8) | 2.6% | 2.8% |
| 13 | 0.10 | 10 | 2 / 0 / 0 | 18 / 18 | 4 / 180 (2.2%) | 0.8696 (−1.3) | 3.1% | 3.2% |
| 9 | 0.45 | 10 | 9 / 0 / 0 | 77 / 81 (95%) | 0 / 110 | 0.8657 (−1.7) | 5.3% | 10.6% |
| 14 | 0.00 | 42 | 0 / 0 / 0 | n/a | 10 / 200 (5.0%) | 0.8693 (−1.0) | 3.7% | 3.7% |
| 15 | 0.05 | 42 | 1 / 0 / 0 | 9 / 9 | 8 / 190 (4.2%) | 0.8721 (−0.8) | 3.7% | 3.7% |
| 16 | 0.10 | 42 | 2 / 0 / 0 | 18 / 18 | 4 / 180 (2.2%) | 0.8725 (−0.7) | 3.7% | 3.8% |
| 17 | 0.45 | 42 | 9 / 0 / 0 | 81 / 81 (100%) | 0 / 110 | 0.8611 (−1.9) | 2.7% | 3.2% |

- **Attacker recall** counts a malicious client-round as caught if the client is in that round's detected set. The attack starts at round 1, so there are 9 active rounds per attacker; round 0 is excluded.
- **Benign flags** are benign client-rounds flagged over all 10 rounds. They are not the same as benign clients in the final set (the third column), which are zero in every run.
- **Peak ASR** is the highest ASR of any round's global model.

### What the results show

- **The final set is exactly right in all eight runs** at tau 0.5, including the clean runs (empty set). Under the union rule, any benign client ever flagged would also have entered M: 9 benign clients in row 8, 8 in rows 14 and 15, 4 in rows 13 and 16, 2 in row 12.
- **The backdoor does not take hold.** The final ASR stays within a few points of the starting model's (1.4% for seed 10, 3.2% for seed 42), from PMR 0 to 0.45.
- **At PMR 0.45, some attackers slip through, and ASR rises briefly.** In row 9, 4 of the 81 attacker updates were not flagged (rounds 1, 3, 4 and 7, one attacker each). ASR after those rounds was 3.4%, 9.0%, 10.0% and 10.6%, and it fell again in the next round. Row 17 had no misses (81 of 81) and its ASR never exceeded 3.2%.
- **Filtering costs 0.5 to 1.9 points of clean accuracy,** largest at PMR 0.45, where nine of the 20 clients are filtered every round. The reason is plausible but untested: each round averages only the eleven benign clients.
- **A single round can flag many benign clients:** 7 in row 14 (round 5) and 6 in row 8 (round 1). They are filtered for that round only, and accuracy barely moved.

---

## 3. Threshold sensitivity (descriptive)

The final set contains every client flagged in at least tau × 10 rounds. This sweep was read off the same runs; it is not independent validation of tau, and tau = 0.5 was configured before the sweep. A malicious client's frequency cannot exceed 0.9, since round 0 has no active attacker.

| Row | Range of tau giving the exact final set |
|---:|---|
| 12 | tau > 0.1 |
| 8 | 0.2 < tau ≤ 0.9 |
| 13 | 0.1 < tau ≤ 0.9 |
| 9 | 0 < tau ≤ 0.7 |
| 14 | tau > 0.2 |
| 15 | 0.1 < tau ≤ 0.9 |
| 16 | 0.1 < tau ≤ 0.9 |
| 17 | 0 < tau ≤ 0.9 |

Across all eight runs, an exact final set required **0.2 < tau ≤ 0.7**; tau = 0.5 lies inside it. Above 0.7, row 9 loses attackers (7 of 9 at tau 0.8 and 0.9).

---

## 4. Delayed enforcement (test set B), seed 10

Detection runs in every round, but flagged models are aggregated in rounds 0–2 and filtered only from round 3 (`--filter_start_round 3`). The backdoor can therefore enter the global model first.

### Row 10: PMR 0.05 (1 attacker)

| Round | Attacker flagged | Aggregated | Clean acc | ASR |
|---:|---|---|---:|---:|
| 0 | no | yes | 0.8743 | 2.5% |
| 1 | yes | yes (filter off) | **0.5420** | **100%** |
| 2 | yes | yes (filter off) | 0.7481 | 31.4% |
| 3 | yes | no | 0.8673 | 15.3% |
| 4 | yes | no | 0.8691 | 11.8% |
| 5 | yes | no | 0.8715 | 11.4% |
| 6 | yes | no | 0.8700 | 7.9% |
| 7 | yes | no | 0.8704 | 7.1% |
| 8 | yes | no | 0.8703 | 7.1% |
| 9 | yes | no | 0.8715 | 7.3% |

The attacker is flagged in all 9 active rounds, and the final set is exact at tau 0.5 (benign flags: 4 of 190). The backdoor peaks right after round 1 and decays once filtering starts. **The final model is nearly clean** (ASR 7.3% against a 1.4% baseline), so there is little left for unlearning to remove at this setting.

### Row 11: PMR 0.45 (9 attackers)

| Round | Attackers flagged (of 9) | Attackers aggregated | Clean acc | ASR |
|---:|---:|---:|---:|---:|
| 0 | 2 (before the attack starts) | 9 | 0.8756 | 1.7% |
| 1 | 9 | 9 (filter off) | 0.8500 | **100%** |
| 2 | 8 | 9 (filter off) | 0.8696 | 87.3% |
| 3 | 4 | 5 | 0.8671 | 92.1% |
| 4 | 8 | 1 | 0.8719 | 62.1% |
| 5 | 9 | 0 | 0.8687 | 31.7% |
| 6 | 9 | 0 | 0.8673 | 29.9% |
| 7 | 8 | 1 | 0.8659 | 39.6% |
| 8 | 8 | 1 | 0.8680 | 45.0% |
| 9 | 6 | 3 | 0.8653 | **88.9%** |

- **The final model is strongly backdoored:** ASR 88.9% with clean accuracy 0.8653, so the main task is not damaged. This is the main input for unlearning and verification.
- **Filtering stops new poison but does not remove what is already inside.** In rounds 5 and 6, when all nine attackers were filtered, ASR only decayed slowly (62% → 32% → 30%). It rose again when attackers leaked through: five got through in round 3 (ASR 92%) and three in round 9 (ASR 89%).
- **Detection weakens once the model is poisoned,** as expected: attacker recall in the filtered rounds was 44% in round 3 and 67% in round 9, against 100% in round 1. Over the 9 active rounds, 69 of 81 attacker updates were flagged (85%).
- **The final set is exact at tau 0.5** (9 / 0 / 0). It stays exact up to tau 0.7, then degrades: 7 / 0 / 2 at tau 0.8 and 1 / 0 / 8 at tau 0.9. A remediation loop that starts at tau 0.5 would therefore not trigger on this run; it would need a higher starting tau, or attackers deliberately left out of M.

---

## 5. Limitations

- Two seeds, one run per configuration; the delayed runs are seed 10 only. The seed also changes the trigger and target class.
- PMR changes both the number of attackers and the scaling applied to each malicious update (about N / m). Differences across PMR are observations with confounds, not isolated effects.
- The warm start is a clean central pre-training standing in for a long clean federated phase; it is valid for IID data only, and the resulting model is better converged than the CrowdGuard paper's, so detection may be easier than in the paper's setting.
- The tau sweep is descriptive and was computed on the same runs it describes.
- The explanation for the accuracy cost at PMR 0.45 (nine of 20 clients filtered each round) is untested.
- ASR is measured with the ground-truth trigger (offline evaluation) and says nothing about what a verifier would recover without it.
- Row 17 has no seed-42 detection-only counterpart, so there is no like-for-like unfiltered comparison for it.
- No unlearning or verification results are reported here.
