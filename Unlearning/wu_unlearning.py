#!/usr/bin/env python
"""Wu et al. federated unlearning on a CrowdGuard handoff:
historical-update subtraction followed by knowledge-distillation repair.

    python wu_unlearning.py HANDOFF.pt --data_root ./data --out theta_U.pt --report report.json

Step 1, subtraction.  For the estimated malicious set M, the updates of the clients in M are
removed from the history of the global model.  Two variants (--variant):

  lazy        (default)  theta_sub = theta_k - sum_t (1/|A_t|) sum_{i in A_t and M} delta_i^t
                         Wu et al.'s adopted rule, Eq. 1 of the backdoor paper ("lazy learning
                         strategy": the attacker is assumed to still participate with a zero update)
                         and Algorithm 1 of the earlier federated-unlearning paper.  Under equal-weight
                         FedAvg a client's contribution to round t is delta/|A_t|, so this subtracts
                         exactly that contribution, and the correction term epsilon_t is left to KD.
  reaverage   (ablation) theta_sub = theta_0 + sum_t mean_{j in A_t minus M} delta_j^t
                         the "initial attempt" the paper rejects: the remaining clients are
                         re-averaged each round (a factor N/(N-|M|) on the benign part), which the
                         paper says magnifies the skew when N is small.  Rounds in which no non-M
                         client was aggregated are skipped.

A_t is the set of clients that were actually aggregated in round t (`aggregated_clients`
in a schema-3 handoff; every client for a schema-2 handoff).  A client in M whose update
was filtered out in some round contributes nothing to subtract in that round.

Step 2, repair.  Wu et al. Eq. 2: the global model theta_k is the teacher and the subtracted
model the student; the student is trained on UNLABELED clean data (the handoff's 2,500 KD
reference images) with the loss  T^2 * KL(softmax(teacher/T) || softmax(student/T))
(alpha = 1, no labels).  At test time the temperature is 1.

The paper does not give T, epochs, learning rate or batch size; the defaults here are starting
values, not tuned.  Do not choose them by looking at the ASR on the held-out evaluation split:
fix them in advance, or use the teacher-student agreement on the held-out slice of the KD
images that distill() reports.

Relation to the architecture (Sections 6-7):
  * M = {i} reduces exactly to Wu's single-target Eq. 1 (variant "lazy"; tested).  For |M| > 1 the
    contributions of all clients in M are subtracted under equal-weight FedAvg (the sum of their
    per-round shares); this is the project's multi-client extension, and "reaverage" is the ablation
    to compare it against.
  * The per-round correction term epsilon_t is NOT computed, by design: it is remedied only
    implicitly by the KD step.
  * Unlearning always runs on the estimated M (unlearn first, recover/verify afterwards).  If M is
    empty there is nothing to unlearn and theta_k is returned unchanged.
  * --force_kd is for calibration only: with an empty M it still runs the KD step from theta_k, which
    gives the KD-only baseline of a clean model (what distillation alone does to a model with no backdoor).
  * The teacher is always the pre-unlearning global model theta_k from the handoff, so repeating the
    stage with a wider M (the tau loop) starts again from theta_k, never from a previous theta_U.
"""

import argparse
import hashlib
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "CrowdGuard"))

from handoff_utils import select_final_m          # noqa: E402
from lightweight_resnet18 import LightweightResNet18   # noqa: E402

VARIANTS = ("lazy", "reaverage")


# ---------------------------------------------------------------------------
# handoff helpers
# ---------------------------------------------------------------------------

def load_handoff(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def client_names(handoff):
    return sorted(handoff["round_history"][0]["updates"])


def aggregated_in_round(record, names):
    """Clients whose update is inside this round's global model."""
    agg = record.get("aggregated_clients")
    return list(names) if agg is None else sorted(agg)


def handoff_with_teacher_round(handoff, round_index):
    """A shallow copy of the handoff whose theta_k is the global model after round `round_index` (0-indexed).

    For calibration only: on a CLEAN handoff the early-round global models are clean models of lower
    accuracy, which gives the KD-only baseline as a function of the teacher's accuracy.  The input is not modified.
    """
    history = handoff["round_history"]
    if not 0 <= round_index < len(history):
        raise IndexError(f"round {round_index} is out of range (the handoff has {len(history)} rounds, 0-indexed)")
    out = dict(handoff)
    out["theta_k"] = history[round_index]["global_model_after"]
    return out


def resolve_m(handoff, m=None, tau=None, drop=()):
    """The set M to unlearn: explicit list, or frequency rule at tau, or the handoff's final M.

    `drop` removes clients from the chosen set (to test what a missed attacker does).
    """
    names = client_names(handoff)
    if m is not None:
        chosen = set(m)
    elif tau is not None:
        chosen = set(select_final_m(handoff["round_history"], "frequency", tau))
    else:
        chosen = set(handoff["final_M"])
    chosen -= set(drop)
    unknown = chosen - set(names)
    if unknown:
        raise ValueError(f"unknown clients in M: {sorted(unknown)}")
    return sorted(chosen)


def historical_state_bytes(handoff):
    """Bytes of per-client, per-round updates the server retains for this stage (architecture Sec. 14)."""
    return sum(t.numel() * t.element_size()
               for rec in handoff["round_history"]
               for upd in rec["updates"].values() for t in upd.values())


def macro_f1(pred, true, num_classes=10):
    """Macro-averaged F1 over classes (a class absent from both predictions and labels counts as 0)."""
    total = 0.0
    for c in range(num_classes):
        tp = int(((pred == c) & (true == c)).sum())
        fp = int(((pred == c) & (true != c)).sum())
        fn = int(((pred != c) & (true == c)).sum())
        denom = 2 * tp + fp + fn
        total += 0.0 if denom == 0 else 2 * tp / denom
    return total / num_classes


# ---------------------------------------------------------------------------
# step 1: historical-update subtraction
# ---------------------------------------------------------------------------

def subtract_updates(handoff, M, variant="lazy"):
    """Return (state_dict, info).  Floating tensors are accumulated in float64."""
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    history = handoff["round_history"]
    theta_0, theta_k = handoff["theta_0"], handoff["theta_k"]
    names = client_names(handoff)
    M = set(M)
    float_keys = [k for k, v in theta_0.items() if torch.is_floating_point(v)]
    base = theta_0 if variant == "reaverage" else theta_k
    acc = {k: base[k].detach().cpu().double().clone() for k in float_keys}
    info = {"variant": variant, "rounds": len(history), "rounds_touching_M": 0,
            "m_updates_removed": 0, "rounds_skipped_no_benign_left": 0}

    for rec in history:
        agg = aggregated_in_round(rec, names)
        in_m = [n for n in agg if n in M]
        rest = [n for n in agg if n not in M]
        if in_m:
            info["rounds_touching_M"] += 1
            info["m_updates_removed"] += len(in_m)
        if variant == "reaverage":
            if not rest:
                info["rounds_skipped_no_benign_left"] += 1
                continue
            for k in float_keys:
                acc[k] += sum(rec["updates"][n][k].double() for n in rest) / len(rest)
        else:
            if not in_m:
                continue
            for k in float_keys:
                acc[k] -= sum(rec["updates"][n][k].double() for n in in_m) / len(agg)

    out = {}
    for k, v in theta_k.items():
        out[k] = acc[k].to(v.dtype) if k in acc else v.detach().cpu().clone()
    # Subtraction can push a BatchNorm running variance below zero; clamp it (the KD step
    # re-estimates the running statistics anyway).
    clamped = 0
    for k in float_keys:
        if k.endswith("running_var"):
            clamped += int((out[k] < 0).sum())
            out[k] = out[k].clamp(min=0)
    info["running_var_clamped"] = clamped
    return out, info


# ---------------------------------------------------------------------------
# step 2: knowledge-distillation repair (unlabeled data, alpha = 1)
# ---------------------------------------------------------------------------

def _logits(model, images, batch_size, device):
    out = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            out.append(model(images[i:i + batch_size].to(device)).cpu())
    return torch.cat(out)


def kd_loss(student_logits, teacher_logits, temperature):
    """T^2 * KL(softmax(teacher/T) || softmax(student/T)); no labels are involved."""
    return F.kl_div(F.log_softmax(student_logits / temperature, dim=1),
                    F.softmax(teacher_logits / temperature, dim=1),
                    reduction="batchmean") * temperature * temperature


def distill(teacher_state, student_state, images, temperature=4.0, epochs=40, lr=0.01,
            momentum=0.9, batch_size=64, holdout=250, seed=0, device="cpu"):
    """Train the student on the teacher's soft outputs.  Returns (state_dict, history).

    `images` are unlabeled, already normalized.  `holdout` of them are kept out of training
    and used only to monitor teacher-student agreement and KL (T = 1) after each epoch.
    """
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(images), generator=g)
    hold = images[perm[:holdout]] if holdout else images[:0]
    train = images[perm[holdout:]]
    if len(train) < 2:
        raise ValueError("not enough KD images to train on")

    teacher = LightweightResNet18().to(device)
    teacher.load_state_dict(teacher_state)
    student = LightweightResNet18().to(device)
    student.load_state_dict(student_state)
    teacher_train = _logits(teacher, train, batch_size, "cpu" if device == "cpu" else device)
    teacher_hold = _logits(teacher, hold, batch_size, device) if len(hold) else None

    opt = torch.optim.SGD(student.parameters(), lr=lr, momentum=momentum)
    history = []
    for epoch in range(epochs):
        student.train()
        order = torch.randperm(len(train), generator=g)
        total, count = 0.0, 0
        for i in range(0, len(train), batch_size):
            idx = order[i:i + batch_size]
            if len(idx) < 2:                       # BatchNorm needs at least 2 samples
                continue
            x = train[idx].to(device)
            t = teacher_train[idx].to(device)
            opt.zero_grad()
            loss = kd_loss(student(x), t, temperature)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
            count += len(idx)
        row = {"epoch": epoch + 1, "train_loss": total / max(count, 1)}
        if teacher_hold is not None:
            s_hold = _logits(student, hold, batch_size, device)
            row["hold_agreement"] = float((s_hold.argmax(1) == teacher_hold.argmax(1)).float().mean())
            row["hold_kl_T1"] = float(kd_loss(s_hold, teacher_hold, 1.0))
        history.append(row)

    student.eval()
    return {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}, history


# ---------------------------------------------------------------------------
# the whole stage
# ---------------------------------------------------------------------------

def unlearn(handoff, M, kd_images, variant="lazy", skip_kd=False, force_kd=False, **kd_params):
    """Subtraction + KD.  Returns dict(theta_k, theta_sub, theta_u, info, history).

    force_kd is for calibration only: with an empty M it still runs the KD step, starting the student
    from theta_k itself (nothing is subtracted).  That is the KD-only baseline of a clean model.
    """
    theta_k = {k: v.detach().cpu().clone() for k, v in handoff["theta_k"].items()}
    if not M and not force_kd:
        return {"theta_k": theta_k, "theta_sub": theta_k, "theta_u": theta_k, "history": [],
                "info": {"no_op": True, "reason": "M is empty, nothing to unlearn", "variant": variant}}
    t0 = time.perf_counter()
    if M:
        theta_sub, info = subtract_updates(handoff, M, variant)
    else:
        theta_sub = {k: v.clone() for k, v in theta_k.items()}
        info = {"variant": variant, "rounds": len(handoff["round_history"]), "rounds_touching_M": 0,
                "m_updates_removed": 0, "rounds_skipped_no_benign_left": 0, "running_var_clamped": 0,
                "forced_kd": True}
    info["no_op"] = False
    info["subtraction_seconds"] = time.perf_counter() - t0
    if skip_kd:
        return {"theta_k": theta_k, "theta_sub": theta_sub, "theta_u": theta_sub, "history": [],
                "info": info}
    t1 = time.perf_counter()
    theta_u, history = distill(theta_k, theta_sub, kd_images, **kd_params)
    info["kd_seconds"] = time.perf_counter() - t1
    return {"theta_k": theta_k, "theta_sub": theta_sub, "theta_u": theta_u, "history": history,
            "info": info}


def load_kd_images(handoff, data_root):
    """The handoff's KD-reference test images, normalized; labels are deliberately dropped."""
    from torchvision import datasets, transforms
    from evaluate_handoff import MEAN, STD
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    test = datasets.CIFAR10(root=data_root, train=False, download=True, transform=tf)
    return torch.stack([test[i][0] for i in handoff["test_split"]["kd_indices"]])


def evaluate_states(handoff, states, data_root, device="cpu"):
    """Clean accuracy, macro-F1 and ASR (ground-truth trigger, held-out images only) per named state."""
    from evaluate_handoff import attack_success_rate, build_eval_tensors
    images, labels, triggered, target = build_eval_tensors(handoff, data_root)
    model = LightweightResNet18().to(device)
    out = {}
    for name, state in states.items():
        model.load_state_dict(state)
        model.eval()
        preds = []
        with torch.no_grad():
            for i in range(0, len(images), 500):
                preds.append(model(images[i:i + 500].to(device)).argmax(1).cpu())
        preds = torch.cat(preds)
        out[name] = {"clean_accuracy": float((preds == labels).float().mean()),
                     "macro_f1": macro_f1(preds, labels),
                     "asr": attack_success_rate(model, triggered, target, device)}
    return out


def save_checkpoint(path, state, meta):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save({"state_dict": state, "meta": meta}, tmp)
    os.replace(tmp, path)


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("handoff")
    p.add_argument("--data_root", default="./data")
    p.add_argument("--out", help="write the unlearned model here ({state_dict, meta})")
    p.add_argument("--report", help="write a JSON report here")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--m", nargs="*", help="explicit client names to unlearn")
    g.add_argument("--tau", type=float, help="use the frequency rule at this tau instead of the handoff's final M")
    p.add_argument("--drop", nargs="*", default=[], help="remove these clients from M (missed-attacker test)")
    p.add_argument("--variant", choices=VARIANTS, default="lazy")
    p.add_argument("--skip_kd", action="store_true", help="subtraction only (the paper's UL-Subtract)")
    p.add_argument("--teacher_round", type=int, default=None,
                   help="calibration only (needs --force_kd and an empty M): use the global model after this round "
                        "(0-indexed) of a CLEAN handoff as theta_k, to get the KD-only baseline of a less accurate clean model")
    p.add_argument("--force_kd", action="store_true",
                   help="calibration only: with an empty M still run KD from theta_k (the KD-only baseline of a clean model)")
    p.add_argument("--temperature", type=float, default=4.0)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--holdout", type=int, default=250)
    p.add_argument("--kd_seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    t0 = time.time()
    handoff = load_handoff(args.handoff)
    M = resolve_m(handoff, m=args.m, tau=args.tau, drop=args.drop)
    if args.teacher_round is not None:
        if not args.force_kd or M:
            p.error("--teacher_round is for the KD-only baseline of a clean handoff: it needs --force_kd and an empty M")
        handoff = handoff_with_teacher_round(handoff, args.teacher_round)
        print(f"teacher = the global model after round {args.teacher_round} (calibration, not theta_k)")
    truth = set(handoff.get("ground_truth_malicious_clients", []))
    tp, fp, fn = len(set(M) & truth), len(set(M) - truth), len(truth - set(M))
    print(f"M ({len(M)} clients): {M}")
    print(f"vs ground truth: TP {tp}  FP {fp}  FN {fn}   variant: {args.variant}")

    kd_params = dict(temperature=args.temperature, epochs=args.epochs, lr=args.lr,
                     momentum=args.momentum, batch_size=args.batch_size, holdout=args.holdout,
                     seed=args.kd_seed, device=args.device)
    need_kd = (bool(M) or args.force_kd) and not args.skip_kd
    kd_images = load_kd_images(handoff, args.data_root) if need_kd else None
    result = unlearn(handoff, M, kd_images, variant=args.variant, skip_kd=args.skip_kd,
                     force_kd=args.force_kd, **kd_params)
    print("subtraction:", {k: v for k, v in result["info"].items()})

    states = {"theta_k (before)": result["theta_k"]}
    if not result["info"].get("no_op"):
        states["after subtraction"] = result["theta_sub"]
        if not args.skip_kd:
            states["after KD (theta_U)"] = result["theta_u"]
    metrics = evaluate_states(handoff, states, args.data_root, args.device)
    base = metrics["theta_k (before)"]
    print(f"\n{'model':<24} {'clean acc':>9} {'change':>8} {'macro-F1':>9} {'ASR':>7}")
    for name, m in metrics.items():
        m["clean_accuracy_change_vs_theta_k"] = m["clean_accuracy"] - base["clean_accuracy"]
        print(f"{name:<24} {m['clean_accuracy']:>9.4f} {m['clean_accuracy_change_vs_theta_k']:>+8.4f} "
              f"{m['macro_f1']:>9.4f} {m['asr']:>7.4f}")
    efficiency = {"historical_state_bytes": historical_state_bytes(handoff),
                  "historical_state_mib": historical_state_bytes(handoff) / 2**20,
                  "subtraction_seconds": result["info"].get("subtraction_seconds"),
                  "kd_seconds": result["info"].get("kd_seconds")}
    print("efficiency:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in efficiency.items()})
    if result["history"]:
        last = result["history"][-1]
        print("\nKD, last epoch:", {k: round(v, 4) for k, v in last.items()})

    cfg = handoff.get("config", {})
    meta = {"stage": "wu_unlearning", "source_handoff": os.path.basename(args.handoff),
            "source_handoff_sha256": _sha256(args.handoff), "variant": args.variant,
            "M": list(M), "no_op": bool(result["info"].get("no_op")), "skip_kd": bool(args.skip_kd),
            "forced_kd": bool(result["info"].get("forced_kd")), "teacher_round": args.teacher_round,
            "kd": {k: v for k, v in kd_params.items() if k != "device"},
            "seed": cfg.get("seed"), "pmr": cfg.get("pmr"),
            "aggregation_mode": cfg.get("aggregation_mode", "detection_only")}
    if args.out:
        save_checkpoint(args.out, result["theta_u"], meta)
        print(f"\nsaved {args.out}")
    if args.report:
        with open(args.report, "w") as handle:
            json.dump({"meta": meta, "ground_truth": sorted(truth),
                       "m_vs_truth": {"tp": tp, "fp": fp, "fn": fn},
                       "subtraction": result["info"], "metrics": metrics, "efficiency": efficiency,
                       "kd_history": result["history"], "seconds": time.time() - t0},
                      handle, indent=2)
        print(f"saved {args.report}")


if __name__ == "__main__":
    main()
