# CrowdGuard: Federated Backdoor Detection and Handoff

## Overview

This directory implements and evaluates the **CrowdGuard detection stage** of a larger Verifiable Federated Unlearning pipeline. It is a detection stage *adapted* from CrowdGuard for that pipeline, not a reproduction of the paper: the aim is to produce a realistic backdoored (or clean) federated model, a record of who was flagged, and a validated handoff for the downstream Wu unlearning and BAERASER verification stages. The paper's reported numbers are used as a sanity check, not as a benchmark.

The current work focuses on CIFAR-10 federated learning with **IID client data**, backdoor detection, recording client-update history, and producing a validated handoff. Experiments are 10-round studies; they are not the proposed future deployment workflow in which CrowdGuard runs periodically during a much longer training job. Non-IID (Dirichlet) partitions are supported for cold-start runs but are deferred for the main pipeline (see Limitations).

### Current pipeline

```text
CIFAR-10 federated training
        |
        v
CrowdGuard-style HLBIM validation
        |
        v
Stacked-clustering aggregation of validator votes
        |
        v
Per-round detected-client sets M_t
        |
        v
Detection history + historical client-update capture
        |
        v
Final malicious-client set M
        |
        v
Validated handoff for downstream unlearning
```

The downstream stages are in `../Unlearning/` and `../Verification/`. This folder prepares the model, detection results, and historical information required by that workflow; it does not by itself establish that unlearning successfully removes a backdoor.

## Scope and implementation boundaries

The project adapts ideas from CrowdGuard and integrates them into a project-specific federated-learning and handoff pipeline. It should not be described as an exact reproduction of every detail of the original CrowdGuard paper.

This implementation includes:

- CIFAR-10 training with 20 logical clients.
- IID and Dirichlet-based data partition configurations.
- A lightweight CIFAR-10-compatible ResNet-18-style model.
- A scaling-based backdoor attack with a fixed-size pixel trigger.
- HLBIM-style hidden-layer analysis and stacked-clustering vote aggregation.
- Commit–reveal handling for validator votes.
- Detection history and a configurable rule for constructing the final malicious-client set.
- Historical client-update capture and handoff generation.
- Two aggregation modes (`detection_only`, `hybrid_filter`) and an optional clean central warm start.
- Handoff integrity validation and post-hoc evaluation scripts/notebooks.

### Aggregation modes (`--aggregation_mode`)

In the original CrowdGuard workflow, suspicious models are filtered before aggregation. This project supports two modes:

| Mode | Behaviour | Used for |
|---|---|---|
| `detection_only` (default) | All participating client models remain in equal-weight FedAvg, including models flagged by CrowdGuard. | Producing a backdoored global model plus the client history for the downstream unlearning stage. |
| `hybrid_filter` | Clients flagged in a round are left out of that round's FedAvg, from `--filter_start_round` on (0-indexed; earlier rounds aggregate everyone). Detection runs and is recorded in every round either way. If every client is flagged, the round falls back to aggregating all and records `aggregation_fallback_all`. | Prevention (CrowdGuard on from round 0: no backdoor should enter), and delayed enforcement (e.g. `--filter_start_round 3`: the backdoor enters during the unfiltered rounds, for the unlearning and verification stages). |

Do not describe `detection_only` runs as removing malicious updates. In `hybrid_filter` runs, filtered updates are still stored in the handoff (`updates`), but they are not part of the global model after that round: the record's `aggregated_clients` lists the clients that were. The Wu stage may only subtract a client's update from rounds in which that client was aggregated.

### Warm start (`--init_checkpoint`)

The paper attacks a model after 1,000 clean rounds; a 10-round run from random initialisation is a different regime. Because 1,000 federated rounds are not feasible here, the global model can start from a **clean central pre-training checkpoint** produced by `pretrain_central.py` (CIFAR-10 training set only, fixed epochs, no test-set selection). This stands in for a long clean FedAvg phase and is only a fair substitute for **IID** data, so `--init_checkpoint` is rejected with `--partition dirichlet`.

State this deviation in any write-up: central training differs from federated training (augmentation, a cosine schedule, weight decay, pooled data), and the resulting model is better converged than the paper's, so detection may be easier than in the paper's setting. The handoff records the checkpoint's SHA-256 and metadata, and `validate_handoff.py --init-checkpoint <file>` checks that `theta_0` is exactly that checkpoint.

```bash
python pretrain_central.py --seed 10 --epochs 40 --out warm_ckpts/warm_seed10.pt
python cifar10_crowdguard.py --pmr 0.45 --seed 10 --init_checkpoint warm_ckpts/warm_seed10.pt   # detection-only
python cifar10_crowdguard.py --pmr 0.45 --seed 10 --init_checkpoint warm_ckpts/warm_seed10.pt \
    --aggregation_mode hybrid_filter --filter_start_round 3                                    # delayed enforcement
```

## Experimental configuration

The standard configuration in `experiment_config.py` uses the following defaults. Individual handoffs record their run-specific configuration; use that metadata when reporting a particular experiment.

| Setting | Default |
|---|---:|
| Dataset | CIFAR-10 |
| Training set | 50,000 images |
| Held-out test set | 10,000 images before the evaluation split |
| Logical clients | 20 |
| Samples per client | 2,500 for the IID partition |
| Client participation | All clients each round |
| Federated rounds | 10 |
| Local epochs | 10 |
| Batch size | 64 |
| Learning rate | 0.01 |
| Momentum | 0.9 |
| Aggregation | Equal-weight FedAvg |
| Model | Lightweight ResNet-18-style |
| Trigger | 6 × 6 RGB pixel patch |
| Attack objective parameter (`alpha`) | 0.70 |
| Default PMR | 0.05 |
| Default seed | 10 |
| Initialisation | Random (cold); `--init_checkpoint` for a clean central warm start (IID only) |
| Aggregation mode | `detection_only`; `hybrid_filter` with `--filter_start_round` (default 0) |
| Final-set rule | Frequency |
| Default frequency threshold (`final_m_tau`) | 0.5 |
| KD-reference split | 2,500 test images, stratified |
| Remaining held-out evaluation split | 7,500 test images |

For non-IID runs, the partition is controlled by `partition="dirichlet"` and `dirichlet_alpha`. Do not infer a run's partition solely from a default configuration: prefer the metadata stored in its handoff, with the filename as a documented fallback for older handoffs that omit the partition field.

## Attack configuration

The experiment uses a project-specific constrain-and-scale backdoor attack. The attack configuration includes a clean classification objective, an anomaly/constrain component, trigger injection, and malicious-update scaling. The parameter `alpha` is part of the attack objective; it is distinct from the Dirichlet partition parameter `dirichlet_alpha`.

For 20 clients, the tested Poisoned Model Ratio (PMR) settings correspond to approximately:

| PMR | Malicious clients |
|---:|---:|
| 0.00 | 0 |
| 0.05 | 1 |
| 0.10 | 2 |
| 0.45 | 9 |

The implementation scales malicious updates approximately in proportion to `num_clients / num_malicious_clients`. Consequently, PMR changes both the number of malicious clients and the scaling applied to each malicious update. Performance differences across PMR settings should not be attributed to PMR alone without further controlled experiments.

The trigger is a 6 × 6 RGB patch. Its size is fixed for the experiment; the trigger position, RGB pattern, and target label are run-specific values recorded in the handoff as applicable. Evaluation ASR excludes test examples whose true label already equals the target label.

## Detection procedure

At each round, client models are analysed using hidden-layer representations. The HLBIM-style procedure computes distance-based features, applies PCA and statistical tests, and iteratively identifies suspicious models. Individual validator decisions are then combined using the project's stacked-clustering procedure.

The per-round result is a detected-client set, denoted `M_t`. Detection results are recorded for subsequent auditing and evaluation. Commit–reveal records support consistency checks on the reported votes; they should not be interpreted as proof that the underlying detector is accurate.

### Final malicious-client set

The current default is:

```python
final_m_rule = "frequency"
final_m_tau = 0.5
```

A client is included in the final set `M` when its detection frequency meets the configured threshold across the recorded rounds. With 10 rounds and `tau = 0.5`, this requires detection in at least 5 rounds. The repository also supports a `union` rule, which includes any client detected at least once.

Threshold sweeps are sensitivity analyses. If a threshold is chosen after inspecting these same experiments, report it as an empirical choice rather than independent validation. Keep round-level false-positive events separate from false-positive clients remaining in the final set `M`.

## Handoff and evaluation

The handoff preserves the final global model and the history needed by the downstream workflow. The exact schema is defined by the handoff utilities and validator in the repository.

The evaluation notebook operates on **saved handoffs**; it does not retrain the federated models. Its workflow is to:

1. Locate the intended `.pt` handoff files.
2. Run the repository's handoff-integrity validator.
3. Read configuration and detection metadata from each handoff.
4. Evaluate the initial and per-round global models on held-out clean accuracy and attack success rate (ASR).
5. Calculate per-round and final-set detection metrics and threshold-sensitivity tables.
6. Export CSV tables and figures for the report.

A successful handoff validation establishes internal consistency for the checks implemented by the validator. It does not independently prove detection effectiveness, unlearning effectiveness, or generalisation to unseen settings.

### Data split

The test set is divided into a stratified KD-reference subset and a separate held-out evaluation subset. The standard split uses 2,500 images for the KD reference data and 7,500 images for evaluation. Use the recorded split metadata when evaluating a handoff, and do not use the KD-reference subset as the held-out evaluation set.

### Recommended reporting outputs

For the main report, prioritize:

- A final-model table containing clean accuracy, ASR, and final-set detection metrics.
- Clean-accuracy and ASR trajectories by round, with readable legends and clear partition labels.
- A small number of representative round-level detection heatmaps.
- A compact comparison of final-set results at the prespecified threshold(s), with threshold-sensitivity results placed in the appendix.

Avoid presenting every generated plot in the main body. Clearly distinguish round-level detection events from the final set-level classification metrics.

## Repository files

Core implementation and evaluation files include:

- `cifar10_crowdguard.py` — federated training and CrowdGuard experiment entry point.
- `experiment_config.py` — experiment defaults and validation.
- `CrowdGuardClientValidation.py` and related detection modules — client-side validation logic.
- `commit_reveal.py` — commit–reveal vote handling.
- `pretrain_central.py` — clean central warm-start pre-training (IID stand-in for a long clean FedAvg phase).
- `handoff_utils.py` — handoff construction and supporting utilities.
- `validate_handoff.py` — handoff integrity checks (schema 2 and 3; weight bookkeeping follows the clients actually aggregated in each round).
- `evaluate_handoff.py` — evaluation of saved handoffs.
- `ExperimentMatrix.md` — experiment configurations and their status.
- The handoff-evaluation notebook — batch validation, evaluation, tables, and report figures for saved `.pt` files.

Use the filenames present in the checked-out branch; notebook filenames may differ between versions.

## Running and evaluating

Run commands from this folder (`CrowdGuard/`) and use the Python environment configured for the project. Before a full experiment, use the project's smoke configuration or tests to check the pipeline on a small workload.

A typical training invocation is:

```bash
python cifar10_crowdguard.py --help
```

Use the arguments shown by the checked-out version of the script to launch a run; do not assume that every configuration field is exposed as a command-line argument. Record the Git commit, run configuration, and generated handoff for reproducibility.

To validate a saved handoff (add `--init-checkpoint` for a warm-start run):

```bash
python validate_handoff.py path/to/handoff.pt
python validate_handoff.py path/to/handoff.pt --init-checkpoint warm_ckpts/warm_seed10.pt
```

Tests (no CIFAR-10 download needed): `test_handoff_utils.py`, `test_validate_handoff.py`, `test_aggregation_modes.py`, `test_two_phase_flow.py`, `test_warm_start.py`, and the smoke scripts `local_smoke_test.py` and `local_pipeline_smoke.py`.

To evaluate a saved handoff, use the options supported by the checked-out version of `evaluate_handoff.py`. The evaluation notebook automates this across multiple handoffs and exports consolidated results.

## Runtime and resource considerations

A full experiment can be computationally expensive because every round involves local training for 20 clients as well as detection/validation work. Post-hoc handoff evaluation avoids retraining, but it still performs inference over the saved global models and can take time across many handoffs. Run evaluation on the available CPU/GPU and avoid rerunning training solely to regenerate tables or figures when valid handoffs already exist.

## Limitations

- **Attackers vote honestly.** Malicious clients poison their training, but as validators they run the normal CrowdGuard check. The detection results, including the exact sets at 45% attackers, therefore do not cover attackers who also lie in their votes. This has not been tested.
- The current main protocol uses 10 rounds; it does not evaluate a long-running FL deployment with periodic detection and remediation.
- `detection_only` aggregation intentionally retains flagged updates; at high PMR this lets attackers poison the reference model and detection weakens in later rounds, which is why `hybrid_filter` exists.
- The warm start is a central stand-in for long clean FedAvg and is valid for IID data only. Non-IID runs would need their own federated warm-up; they are deferred until the IID pipeline works end to end.
- Detection has been evaluated on a well-converged warm start; less-converged settings were not tested.
- Results are limited to the completed configurations listed in `ExperimentMatrix.md`.
- Some strongly non-IID (`Dirichlet α = 0.1`) runs were not completed due to process termination; do not report results for those runs unless they are successfully rerun and validated.
- Multiple seeds are available only for selected IID configurations. These are limited robustness checks, not broad estimates of variance.
- PMR settings change both the number of malicious clients and malicious-update scaling; shard assignments may also differ between runs.
- A high detection score does not establish successful unlearning. Post-unlearning clean accuracy and ASR must be evaluated by the downstream stage.

## Reference

Rieger, P., Krauß, T., Miettinen, M., Dmitrienko, A., & Sadeghi, A. R. “CrowdGuard: Federated Backdoor Detection in Federated Learning.” NDSS 2024.
