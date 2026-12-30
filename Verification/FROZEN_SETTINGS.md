# Settings for the final test

Recorded 2026-12-29 and updated 2026-12-30, before any unlearning or verification run on the reserved handoffs (rows 10 and 11). Nothing marked
**frozen** may change after those runs start. Items marked **proposed** still need a decision before then.

## Frozen: unlearning and KD repair

| Setting | Value |
|---|---|
| Subtraction rule | `lazy` |
| Temperature | 4 |
| Epochs | 40 |
| Learning rate / momentum | 0.01 / 0.9 |
| Batch size | 64 |
| KD images | 2,500 unlabeled test images, 250 of them held out for monitoring |
| Teacher | the model before unlearning (`theta_k`) |
| KD seed | 0 |

These are the defaults of `Unlearning/wu_unlearning.py` and `Verification/run_pipeline.py`.

**Why the defaults.** Six alternatives were compared on development handoffs. The rule was fixed before the run: a new
setting had to lower the mean ASR of the three weak cases by at least 5 points without costing accuracy. None did.
ASR after KD, mean of KD seeds 0 and 1:

| Setting | cold 5% seed 10 | warm 5% seed 42 | cold 5% seed 42 | Mean | Gain (points) |
|---|---:|---:|---:|---:|---:|
| **default** (T=4, 40 epochs, lr 0.01) | 42.6% | 23.7% | 13.7% | 26.7% | |
| T=2 | 43.7% | 18.9% | 12.7% | 25.1% | 1.6 |
| T=1 | 44.5% | 16.9% | 13.8% | 25.1% | 1.6 |
| 20 epochs | 48.1% | 25.9% | 15.5% | 29.8% | -3.2 |
| 10 epochs | 39.2% | 17.7% | 17.0% | 24.6% | 2.0 |
| lr 0.003 | 43.3% | 19.8% | 13.5% | 25.6% | 1.1 |
| T=1, 10 epochs | 42.2% | 15.0% | 12.5% | 23.3% | 3.4 |

**Known limitation.** With 5% attackers and no filtering during training, a residual backdoor survives the repair (14% to
43% ASR in the cases above), whichever of these settings is used.

## Proposed: verification

| Setting | Value | Note |
|---|---|---|
| Residual threshold | ASR >= 0.60 and >= clean model + 0.10 | chosen 2026-12-30 (was 0.80); the BAERASER team still has to agree |
| Verifiers per vote | 3 | about 25 minutes each on a Kaggle GPU |
| Tau steps | 0.5, 0.4, 0.3 | |
| KD retries | none | |
| Inconclusive vote | stop, not accepted | |
| Trigger search | full: 729 positions x 10 labels, search seed 0 | |
| BAERASER code | `2d82a1dd8aa388b36110086874fb8d6fbce798bc` | |

**Why 60%.** Twelve development models with known backdoor strength were searched in full. The rule was fixed before the run:
take the lowest threshold at least 5 points above every harmless score (highest so far: 50.9%), and the lowest gap at least
5 points above the largest harmless gap (1.7 points). Backdoored means at least 15% true ASR.

| Model | True ASR | Search score | Clean reference | At 60% |
|---|---:|---:|---:|---|
| 45% seed 10, 5 of 9 attackers missed | 17.7% | 48.3% | 42.9% | missed |
| 5% seed 42, unlearned | 25.8% | 52.9% | 49.0% | missed |
| 5% seed 10, round 2 | 45.1% | 68.5% | 42.9% | caught, wrong label |
| 10% seed 10, round 2 | 53.6% | 43.2% | 42.9% | missed |
| 5% seed 42, round 6 | 65.7% | 71.6% | 49.0% | caught |
| 5% seed 42, round 4 | 72.2% | 75.8% | 49.0% | caught |
| 10% seed 42, round 2 | 79.6% | 88.9% | 49.0% | caught |
| 45% seed 10, round 2 | 87.0% | 79.5% | 42.9% | caught |

This catches 5 of 8, against 1 of 8 at 80%, with no false alarm on the harmless models. Any threshold from 55% to 65% gives
the same result. Of the two unlearned models that still had a backdoor (the first two rows), none was caught; all five
catches are models from the middle of training. Limits: detection is not dependable below about 65% true ASR, and the 53.6% model would be missed at every
safe threshold.

**Why 3 verifiers.** On two seed 42 models, three clients' scores differed by at most 1.2 points and their votes agreed.

**Earlier recovery run** (development handoffs, full search, one verifier per vote, threshold 80%): the backdoored model scored 96.7%. Models
with at most 5% true ASR scored 43.7% to 45.3%, and the clean reference models 42.6% to 50.9%. A model with 25.5% true ASR
scored 51.7% and was accepted. The check therefore detects a strong backdoor but not a partial one.

## Final test

- Row 11 (45% attackers) is the main case: 88.9% ASR before unlearning.
- Row 10 (5% attackers) is reported too, but it ends training at 7.3% ASR, so there is little left to unlearn.
- Each row is run once with these settings, and the result is reported whatever it is.
