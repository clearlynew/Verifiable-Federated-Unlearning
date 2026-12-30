# Wu et al. unlearning stage (historical-update subtraction + KD repair)

This stage takes a CrowdGuard handoff and the estimated malicious-client set `M`, removes the
influence of `M` from the global model, and repairs the result by knowledge distillation. It is
the Wu et al. step of the pipeline; trigger recovery and verification (BAERASER) and the
verification commit-reveal are separate stages.

**Status.** Run on the cold and warm development handoffs; see [RESULTS.md](RESULTS.md). Six other KD settings were
compared with the defaults and none met the rule set beforehand, so the defaults are kept for the final test
(`../Verification/FROZEN_SETTINGS.md`). The reserved handoffs (rows 10 and 11) have not been used.

## Method

1. **Subtraction.** Let `A_t` be the clients actually aggregated in round `t` (`aggregated_clients`
   in a schema-3 handoff; every client for schema 2).
   - `--variant lazy` (default), Wu et al.'s adopted rule (Eq. 1 of the backdoor paper, "lazy learning
     strategy"; Algorithm 1 of the earlier federated-unlearning paper):
     `theta_sub = theta_k - sum_t (1/|A_t|) sum_{i in A_t and M} delta_i^t`.
     Under equal-weight FedAvg a client's contribution to a round is its update divided by `|A_t|`; this
     subtracts exactly that, for every client in `M`. For one client and every client aggregated in every
     round it is Wu's equation (tested).
   - `--variant reaverage` (ablation): `theta_sub = theta_0 + sum_t mean_{j in A_t \ M} delta_j^t`.
     This is the "initial attempt" the paper rejects: the remaining clients are re-averaged every round,
     scaling the benign part by `N / (N - |M|)` (1.05 for one attacker, about 1.8 for nine at `N = 20`),
     which the paper says magnifies the skew.
   - A client in `M` whose update was filtered out in a round contributes nothing to subtract in that round.
   - Floating tensors are accumulated in float64. Integer buffers are copied from `theta_k`.
     BatchNorm running variances are clamped at zero if subtraction pushes them negative.
2. **KD repair.** Teacher = `theta_k`, student = `theta_sub`. Unlabeled data only (the handoff's
   2,500 KD-reference images), loss `T^2 * KL(softmax(teacher/T) || softmax(student/T))`, no labels.
   `T = 1` at test time. The student is trained in train mode, so BatchNorm statistics are re-estimated.
3. If `M` is empty there is nothing to unlearn and `theta_k` is returned unchanged.

The paper gives no values for `T`, epochs, learning rate or batch size. Defaults here: `T = 4`,
SGD with momentum 0.9, learning rate 0.01, batch size 64, 40 epochs, 250 KD images held out to
monitor teacher-student agreement.

**Choosing hyperparameters.** Do not pick them by looking at ASR on the held-out evaluation split.
Fix them in advance, or use the `hold_agreement` / `hold_kl_T1` values in the report. Tune on
development handoffs, freeze, and only then run the test handoffs.

## How this maps onto the architecture (Sections 6, 7, 14)

| Architecture requirement | In this stage |
|---|---|
| `M = {i}` reduces to the single-target Wu subtraction | `--variant lazy` (default) reproduces Wu's adopted Eq. 1 exactly for one client (tested). |
| For `\|M\| > 1` the combination of contributions must be defined and evaluated | Defined as the sum of every `M` client's per-round share (`lazy`). `reaverage`, the paper's rejected rule, is the ablation to compare against. |
| The correction term `epsilon_t` is unresolved by design and remedied only by KD | No correction term is computed or added; the KD step is the only repair. |
| Teacher = pre-unlearning global model, student = unlearned model, clean public/reference data | Teacher is always `theta_k` from the handoff; student is `theta_sub`; data are the 2,500 unlabeled KD-reference images. |
| No client participation | Server-side only. |
| Unlearn first, recover and verify afterwards | The stage always runs on the estimated `M`. An empty `M` returns `theta_k` unchanged (nothing to unlearn). |
| Server retains each client's update per round, with client and round association | Read from the handoff's `round_history[*]["updates"]`; `aggregated_clients` says which were in each round's model. |
| Section 14 metrics | Clean accuracy, macro-F1, change in clean accuracy, pre- and post-unlearning ASR with the ground-truth trigger, subtraction runtime, KD runtime, historical-state storage (all in `--report`). |

The tau loop (widen `M`, unlearn again) starts again from `theta_k` each time, never from a previous `theta_U`.
The KD loss uses the batch mean; the paper does not say whether it is summed or averaged.

## Where each setting comes from

Checked against the Wu et al. backdoor paper, its earlier federated-unlearning paper (arXiv 2201.09441)
and Hinton et al. (arXiv 1503.02531):

| Setting | Source |
|---|---|
| Subtraction `theta_k - (1/N) sum delta_i` (lazy learning), epsilon left to KD | Backdoor paper Eq. 1; earlier paper Algorithm 1 |
| Teacher = original global model, student = subtracted model | Both Wu papers |
| Loss `T^2 * KL(teacher/T ‖ student/T)`, alpha = 1, no labels | Backdoor paper Eq. 2; the `T^2` factor is Hinton's ("the magnitudes of the gradients produced by the soft targets scale as 1/T^2 ... multiply them by T^2") |
| A higher temperature while distilling, T = 1 afterwards | Both Wu papers and Hinton. No number is given in either Wu paper. |
| Unlabeled data, excluding client data, the size of one client's dataset | Both Wu papers |
| `T = 4` | Ours. Hinton found 2.5 to 4 best for a *smaller* student; here teacher and student have the same size, so that range is only a loose guide. |
| 40 epochs | Ours. The earlier paper only notes the model "is quickly recovered within five epochs of distillation" (MNIST, its Fig. 3 runs to 30), so 5 to 30 is a plausible range to try. |
| Learning rate, optimizer, batch size, loss reduction (sum or mean), BatchNorm handling | Not stated in any of the three papers I could read; ours. |

## Usage

Run from this folder (it imports from the sibling `CrowdGuard/` folder):

```bash
python wu_unlearning.py path/to/crowdguard_handoff.pt --data_root ./data --out theta_U.pt --report report.json
```

| Option | Meaning |
|---|---|
| `--m A B ...` | unlearn these clients instead of the handoff's `final_M` |
| `--tau 0.8` | recompute `M` with the frequency rule at this tau |
| `--drop X` | remove a client from `M` (what happens if an attacker is missed) |
| `--variant lazy\|reaverage` | subtraction variant (default `lazy`) |
| `--skip_kd` | subtraction only (the paper's UL-Subtract) |
| `--teacher_round R` | calibration only (needs `--force_kd` and an empty `M`): use the global model after round `R` (0-indexed) of a clean handoff as `theta_k`. Early-round models are clean models of lower accuracy, so this gives the KD-only baseline as a function of the teacher's accuracy. |
| `--force_kd` | calibration only: with an empty `M`, still run KD from `theta_k`. Run it on a clean handoff to get the KD-only baseline of a model with no backdoor (what distillation alone does to ASR and accuracy). |
| `--temperature --epochs --lr --momentum --batch_size --holdout --kd_seed` | KD settings |

It prints clean accuracy (and its change), macro-F1 and ASR (ground-truth trigger from the handoff,
held-out images only, offline evaluation) for the model before, after subtraction, and after KD,
plus the stage runtimes and the size of the retained history. `--out` writes
`{"state_dict", "meta"}`; `meta` records `M`, the variant, the KD settings and the source
handoff's SHA-256. The checkpoint loads with BAERASER's `load_checkpoint`.

## Tests

```bash
python test_wu_unlearning.py
```

Needs torch and the sibling `CrowdGuard/` folder; no CIFAR-10 download.

## Known limitations and open points

- With 5% attackers and no filtering during training, part of the backdoor can survive the repair (see RESULTS.md).
- Normalization follows CrowdGuard (std 0.2023, 0.1994, 0.2010). The BAERASER commit used by the verification stage
  (`2d82a1d`) uses the same values; the pipeline refuses to run if they differ.
- `M` is given by client name. The handoff's names reveal ground truth (`benign_*`, `malicious_*`);
  the verification stage replaces them by neutral aliases.
- Client updates of all rounds are read from the handoff, so it needs the full handoff (about 244 MiB).
- The subtraction only removes updates that were aggregated; an attacker missing from `M` keeps its backdoor.
