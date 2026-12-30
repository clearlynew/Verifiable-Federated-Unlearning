# CrowdGuard: warm-start, detection-only runs (rows 1 to 7)

Same setup as `RESULTS_V3.md` (clean warm start, 20 clients, 10 rounds, IID), but flagged clients stay in every round's average.
This leaves a strong backdoor on purpose, as development input for the unlearning and verification stages. Notebook:
`crowdguard-warmstart-detection-only.ipynb`. Accuracy and ASR after every round:
[`warm_detonly_evaluation.csv`](warm_detonly_evaluation.csv).

| Row | PMR | Seed | Final M at tau 0.5 (TP / FP / FN) | Attacker updates flagged, rounds 1-9 | Benign updates flagged, all rounds | Clean accuracy | Final ASR |
|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | 0.00 | 10 | 0 / 0 / 0 | n/a | 5 / 200 | 87.3% | 2.9% |
| 2 | 0.05 | 10 | 1 / 0 / 0 | 9 / 9 | 5 / 190 | 79.6% | 91.3% |
| 3 | 0.10 | 10 | 2 / 0 / 0 | 18 / 18 | 6 / 180 | 83.0% | 98.0% |
| 4 | 0.45 | 10 | 9 / 0 / 0 | 67 / 81 | 1 / 110 | 86.7% | 99.8% |
| 5 | 0.00 | 42 | 0 / 0 / 0 | n/a | 2 / 200 | 87.0% | 3.3% |
| 6 | 0.05 | 42 | 1 / 0 / 0 | 9 / 9 | 3 / 190 | 77.2% | 100% |
| 7 | 0.10 | 42 | 2 / 0 / 0 | 18 / 18 | 2 / 180 | 83.5% | 99.3% |

- The final set is exact in all seven runs. The least-flagged attacker was flagged in 6 of 10 rounds (row 4), the
  most-flagged honest client in 2.
- Without filtering, detection weakens at PMR 0.45 (67 of 81 updates flagged, against 77 of 81 with filtering).
- The limitations in `RESULTS_V3.md` apply, including that attackers vote honestly.
