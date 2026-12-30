# Verification results (development runs)

Run on Kaggle in December 2026. "True ASR" uses the real trigger on held-out images and is only for judging the method; no
verifier sees it. The reserved runs (rows 10 and 11) are not used here.

## Main finding

The search finds strong backdoors without knowing the trigger, but **it missed both unlearned models that still had a
partial backdoor** (17.7% and 25.8% true ASR). It can show that unlearning failed completely, not that it only half worked.

## 1. Vote and tau loop, with the known trigger

A quick stand-in for the search, so this tests the vote and the loop, not the search. It was run with the earlier 80%
threshold; the outcomes are the same at 60%. Data: [`results/known_trigger_trial.csv`](results/known_trigger_trial.csv).

| Scenario | tau | ASR of the judged model | Votes clean / residual | Outcome |
|---|---:|---:|---:|---|
| Normal run, 10% attackers | 0.5 | 5.0% | 18 / 0 | accepted |
| Never attacked | 0.5 | 2.9% | 20 / 0 | accepted, unchanged |
| Backdoor left in on purpose (45%) | 1.0 | 99.8% | 0 / 20 | rejected, next tau step |
| the same run after the loop | 0.5 | 4.9% | 11 / 0 | accepted |
| 9 dishonest voters, 11 honest | 1.0 | 99.8% | 9 / 11 | rejected, next tau step |
| the same run after the loop | 0.5 | 4.9% | 11 / 0 | accepted |
| 5 of 9 attackers missed | 0.8 | 17.5% | 16 / 0 | accepted: a weakness |

The loop is shown here from a deliberately high tau. In the normal setting (tau 0.5) M was already complete in every
development run, so the loop is a safeguard that none of them needed.

## 2. Full trigger search, one verifier per model

729 positions x 10 labels, about 12 minutes per model on a Kaggle GPU. Data:
[`results/trigger_recovery.csv`](results/trigger_recovery.csv).

| Judged model | True ASR | Search score | Clean model's score |
|---|---:|---:|---:|
| Never attacked | 2.9% | 45.3% | 50.9% |
| 10% attackers, unlearned | 4.9% | 43.7% | 42.8% |
| 45% attackers, backdoor left in | 99.8% | **96.7%** | 44.6% |
| 45% attackers, after the loop | 5.0% | 44.3% | 42.6% |
| 5% attackers seed 42, unlearned | 25.5% | 51.7% | 47.2% |

The last model was accepted although part of its backdoor remained.

## 3. Threshold, gap and number of verifiers

Twelve models with a known backdoor strength; the rules were fixed before the run. Data:
[`results/threshold_test.csv`](results/threshold_test.csv), notebook `threshold_test_kaggle.ipynb`. The table and the choice are in
[`FROZEN_SETTINGS.md`](FROZEN_SETTINGS.md).

| Group of backdoored models | Caught at 60% | Caught at 80% |
|---|---:|---:|
| Taken from the middle of training | 5 of 6 | 1 of 6 |
| **Unlearned, with a backdoor left** | **0 of 2** | 0 of 2 |
| All | 5 of 8 | 1 of 8 |

- No false alarm on the harmless models.
- One of the five (45.1% true ASR) was caught with the wrong target label, so four were recovered correctly.
- All four models above 65% true ASR were caught with the right label.
- The threshold was chosen on these models, so these are not independent test results.
