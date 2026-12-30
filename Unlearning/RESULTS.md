# Unlearning results (development runs)

Run on Kaggle in December 2026 on detection-only handoffs, where flagged clients stay in the average so that there is a strong
backdoor to remove. Accuracy and ASR are measured on the 7,500 held-out images, ASR with the true trigger. The reserved
runs (rows 10 and 11) are not used here.

Raw numbers: [`results/warm_unlearning.csv`](results/warm_unlearning.csv),
[`results/cold_unlearning.csv`](results/cold_unlearning.csv), [`results/kd_settings_sweep.csv`](results/kd_settings_sweep.csv).
Notebooks: `wu_batch_kaggle.ipynb` and `kd_settings_kaggle.ipynb`.

## Default settings

ASR after KD is the mean over KD seeds 0, 1 and 2, with the lowest and highest in brackets.

| Start | Attackers | Seed | Accuracy before | after subtraction | after KD | ASR before | after subtraction | after KD |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| warm | 5% | 10 | 79.6% | 40.5% | 80.0% | 91.3% | 0.0% | 3.7% (3.3-4.3) |
| warm | 5% | 42 | 77.2% | 37.7% | 77.4% | 100% | 0.0% | **24.1%** (20.8-26.1) |
| warm | 10% | 10 | 83.0% | 55.6% | 81.6% | 98.0% | 0.0% | 5.3% (4.1-6.6) |
| warm | 10% | 42 | 83.5% | 42.8% | 82.8% | 99.3% | 0.0% | 7.0% (6.5-7.8) |
| warm | 45% | 10 | 86.7% | 77.1% | 84.5% | 99.8% | 0.1% | 5.2% (4.9-5.5) |
| cold | 5% | 10 | 47.5% | 15.1% | 45.7% | 99.9% | 0.0% | **45.3%** (41.7-50.3) |
| cold | 5% | 42 | 48.7% | 10.7% | 48.1% | 99.9% | 0.0% | **14.6%** (12.4-16.7) |

- Subtraction removes the backdoor but damages accuracy. KD restores accuracy to within 2.2 points.
- In the 5% cases KD can bring part of the backdoor back. The explanation (the student starts close to the backdoored
  teacher it learns from) is a hypothesis, not a proven cause.

## Is the leftover ASR only a weak model?

No. Clean models given the same KD reach at most 4.2% ASR (warm) and 11.1% (cold, including early-round teachers with accuracies
from 10% to 67%). The cold 5% cases end higher than any of them.

## Attackers missing from M (warm, 45%, seed 10)

| tau | Attackers in M | ASR after KD |
|---:|---:|---:|
| 0.5 | 9 of 9 | 5.2% |
| 0.7 | 8 of 9 | 6.2% |
| 0.8 | 4 of 9 | 17.9% |

## Other KD settings

The rule was fixed first: a new setting had to lower the mean ASR of the three weak cases by at least 5 points without
costing accuracy. The best gained 3.4 points, so the defaults stay. The table is in
[`FROZEN_SETTINGS.md`](../Verification/FROZEN_SETTINGS.md).
