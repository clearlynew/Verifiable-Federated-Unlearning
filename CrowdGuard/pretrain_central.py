"""Central warm-start pre-training for the CrowdGuard LightweightResNet18.

Trains on the CIFAR-10 TRAIN set only (fixed epochs, no test-set selection).
All data lives on the GPU and crop/flip augmentation runs on the GPU, so an epoch takes seconds
(no CPU DataLoader bottleneck).  Saves {"state_dict": ..., "meta": ...}, the format cifar10_crowdguard.py's
--init_checkpoint reads.  The normalisation constants must equal MEAN / STD_DEV in
cifar10_crowdguard.py (test_aggregation_modes.py checks this).
"""
import argparse, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets
from lightweight_resnet18 import LightweightResNet18

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)


def to_float01(arr, dev):
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(dev).float().div_(255.0)


def augment(x01, dev):
    # random crop 32 from 4-padded (pad with black, like torchvision) + horizontal flip, per sample
    b = x01.shape[0]
    xp = F.pad(x01, (4, 4, 4, 4))
    i = torch.randint(0, 9, (b,), device=dev)
    j = torch.randint(0, 9, (b,), device=dev)
    ar = torch.arange(32, device=dev)
    rows = (i[:, None] + ar)[:, None, :, None]
    cols = (j[:, None] + ar)[:, None, None, :]
    bi = torch.arange(b, device=dev)[:, None, None, None]
    ci = torch.arange(3, device=dev)[None, :, None, None]
    out = xp[bi, ci, rows, cols]
    flip = torch.rand(b, device=dev) < 0.5
    return torch.where(flip[:, None, None, None], out.flip(3), out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=10)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--out", required=True)
    p.add_argument("--data_root", default="./data")
    p.add_argument("--train_subset", type=int, default=0,
                   help="smoke tests only: train on the first N training images (0 = all 50,000)")
    a = p.parse_args()

    random.seed(a.seed); np.random.seed(a.seed)
    torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda"
    print("device:", dev, flush=True)

    tr = datasets.CIFAR10(a.data_root, train=True, download=True)
    te = datasets.CIFAR10(a.data_root, train=False, download=True)
    train_data, train_targets = tr.data, tr.targets
    if a.train_subset:
        train_data, train_targets = train_data[:a.train_subset], train_targets[:a.train_subset]
    xtr = to_float01(train_data, dev); ytr = torch.tensor(train_targets, device=dev)
    xte = to_float01(te.data, dev); yte = torch.tensor(te.targets, device=dev)
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1)
    norm = lambda x: (x - mean) / std

    model = LightweightResNet18().to(dev)
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9,
                          weight_decay=a.wd, nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    crit = nn.CrossEntropyLoss()
    n = xtr.shape[0]

    def evaluate():
        model.eval(); ok = 0
        with torch.no_grad():
            for k in range(0, xte.shape[0], 1000):
                out = model(norm(xte[k:k + 1000]))
                ok += (out.argmax(1) == yte[k:k + 1000]).sum().item()
        return ok / xte.shape[0]

    t0 = time.time(); acc = float("nan")
    for ep in range(a.epochs):
        model.train(); tot = 0.0; cnt = 0
        perm = torch.randperm(n, device=dev)
        for k in range(0, n - a.batch_size + 1, a.batch_size):
            idx = perm[k:k + a.batch_size]
            x = norm(augment(xtr[idx], dev)); y = ytr[idx]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, enabled=use_amp):
                loss = crit(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * y.numel(); cnt += y.numel()
        sched.step()
        if (ep + 1) % 5 == 0 or ep + 1 == a.epochs:
            acc = evaluate()
            print(f"epoch {ep+1}/{a.epochs} loss {tot/cnt:.4f} test_acc(info only) {acc:.4f} "
                  f"[{time.time()-t0:.0f}s]", flush=True)
        else:
            print(f"epoch {ep+1}/{a.epochs} loss {tot/cnt:.4f} [{time.time()-t0:.0f}s]", flush=True)

    sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    meta = {"seed": a.seed, "epochs": a.epochs, "batch_size": a.batch_size, "lr": a.lr,
            "weight_decay": a.wd, "optimizer": "SGD nesterov m=0.9 cosine", "augmentation": "crop4+flip (GPU)",
            "data": f"CIFAR-10 train {len(train_targets)}, central, clean", "final_test_acc_info_only": acc}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp"
    torch.save({"state_dict": sd, "meta": meta}, tmp); os.replace(tmp, a.out)
    print("saved", a.out, meta)


if __name__ == "__main__":
    main()
