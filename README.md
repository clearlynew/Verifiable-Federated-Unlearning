# Verifiable Federated Unlearning for Backdoor Removal

A B.Tech research project that finds the clients who planted a backdoor in a federated model, removes what they
contributed, and lets the remaining clients check the result and vote on it.

```text
Federated training  ->  CrowdGuard detection, flagged clients filtered each round
        |
        v
Final malicious set M (flagged in at least tau = 0.5 of the rounds)
        |
        v
Subtract M's saved updates (Wu et al.), then repair by knowledge distillation     <---+
        |                                                                             |
        v                                                                             |
Clients outside M search for a trigger, then vote by commit-reveal                    |
        |                                                                             |
        +-- no trigger found: accept                                                  |
        +-- trigger found: lower tau (0.4, 0.3), widen M, start again  ---------------+
        +-- inconclusive: stop, not accepted
```

## Status

All stages run together as one pipeline on CIFAR-10. **The final test has not been run:** two training runs (rows 10
and 11) are reserved for it, and nothing has been tuned on them. The verification settings are still marked as proposed.

| Stage | Folder | State |
|---|---|---|
| Training, attack, detection and filtering | `CrowdGuard/` | done; exact set of attackers in all 8 warm filtered runs |
| Subtraction and repair | `Unlearning/` | done; works at 10% and 45% attackers, weaker at 5% |
| Trigger search, vote and tau loop | `Verification/` | done; finds strong backdoors, misses partial ones |
| Trigger search code | branch `baeraser-branch` | maintained by another team, used unchanged |

## Main results (development runs)

| Test | Result | Details |
|---|---|---|
| Detection with filtering, 8 warm runs | exact set of attackers in all 8; final attack success rate (ASR) 2.3 to 5.3% | [RESULTS_V3](CrowdGuard/handoff_filegen_v3/RESULTS_V3.md) |
| Unlearning, 5 warm runs without filtering | ASR from 91-100% to 3.7-7.0% in four runs, 24.1% in the fifth | [Unlearning results](Unlearning/RESULTS.md) |
| Verification at the 60% threshold | 5 of 8 backdoored models caught, no false alarms; **0 of the 2 that had been unlearned** | [Verification results](Verification/RESULTS.md) |

## Main limitations

- **Partial backdoors pass verification.** The search finds strong backdoors, but it missed both unlearned models that
  still had one (17.7% and 25.8% ASR). "Accepted" means that no trigger was found, not that the model is clean.
- **Attackers vote honestly during detection.** They poison their training but run the normal CrowdGuard check, so the
  detection results do not cover attackers who also lie in their votes.
- **The repair is weaker with 5% attackers** when nothing was filtered during training.
- **A clean reference model is needed** by the verification stage. Here it comes from a clean run.
- **Narrow scope:** one dataset, one trigger type, two seeds, IID data in the main tests, all clients simulated in one process.

Improving the first two is planned work.

## Setup

Python 3.10. Unlearning, verification and most tests need only:

```bash
pip install -r requirements.txt
```

Training also needs OpenFL and Metaflow, which do not work on Windows; use Linux, WSL or Kaggle:

```bash
pip install -r requirements-training.txt
```

CIFAR-10 is downloaded on first use.

### Run the tests

```bash
python tools/preflight.py --tests
```

This runs every test suite. Suites that need OpenFL are reported as "not run" where it cannot be imported.

### Get the training runs (handoffs)

Each saved training run is about 244 MiB, too large for GitHub.

- Cold-start runs: not published. Ask the authors for a copy.
- Warm-start runs: produce them on Kaggle with the notebooks in `CrowdGuard/handoff_filegen_v3/`
  (`crowdguard-warmstart-detection-only.ipynb` for rows 1 to 7, `crowdguard-warmstart-hybrid.ipynb` for rows 8 to 17).

### Run the pipeline on a handoff

Quick development check with the known trigger (minutes; not a protocol result):

```bash
cd Verification
python run_pipeline.py ATTACKED.pt --clean_model CLEAN.pt --check known_trigger --out_dir runs/dev
```

The real trigger search needs a GPU (about 25 minutes per verifier) and a checkout of the search code:

```bash
git clone -b baeraser-branch https://github.com/clearlynew/Verifiable-Federated-Unlearning.git ../../baeraser-checkout
git -C ../../baeraser-checkout checkout 2d82a1dd8aa388b36110086874fb8d6fbce798bc
python run_pipeline.py ATTACKED.pt --clean_model CLEAN.pt --check recovery --baeraser_root ../../baeraser-checkout --num_verifiers 3 --out_dir runs/real
```

`ATTACKED.pt` is a handoff, and `CLEAN.pt` a clean handoff or checkpoint of the same seed.

## Where things are

| Path | Contents |
|---|---|
| `CrowdGuard/` | training, attack, detection, handoff files; [README](CrowdGuard/README.md), [experiment list](CrowdGuard/ExperimentMatrix.md) |
| `Unlearning/` | subtraction and repair; [README](Unlearning/README.md), [results](Unlearning/RESULTS.md) |
| `Verification/` | vote, verifiers, tau loop, whole pipeline; [README](Verification/README.md), [results](Verification/RESULTS.md), [settings for the final test](Verification/FROZEN_SETTINGS.md) |
| `tools/` | checks to run before a commit |
| `Architecture/`, `Main Reference Papers/` | an earlier architecture document and the papers |

## Built on

- **CrowdGuard** (Rieger et al., NDSS 2024): detection of malicious clients.
- **Wu et al.**: unlearning by subtracting saved updates, repaired by knowledge distillation.
- **BAERASER**: the idea of recovering a trigger from a model. Only a simplified search is used, not its unlearning.

The stages are adaptations for this pipeline, not reproductions of the papers. Third-party code and its licence are
listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
