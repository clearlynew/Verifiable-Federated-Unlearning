"""Who verifies, on which data, and how each verifier reaches its vote.

Two interchangeable checks, both following the same verdict rule: residual if the best attack success rate (ASR) is
at least tau_asr AND at least delta above the clean model's on the same images; clean if it is below tau_asr;
otherwise inconclusive.

  RecoveryCheck      the real protocol: BAERASER-inspired trigger recovery.  The verifier is not told the trigger.
  KnownTriggerCheck  uses the ground-truth trigger from the handoff.  OFFLINE ONLY: a fast stand-in for development,
                     and the "known-trigger vs recovered-trigger" comparison of the experimental plan.
"""

import hashlib
import importlib
import json
import os
import sys

import torch
from torch.utils.data import DataLoader, TensorDataset

import handoff_import  # noqa: F401  (sets up the path)
from adaptive_backdoor import TriggerConfig, apply_trigger
from evaluate_handoff import MEAN, STD
from lightweight_resnet18 import LightweightResNet18
from verification_vote import CLEAN, INCONCLUSIVE, RESIDUAL, state_digest


def make_aliases(names, salt):
    """{client name: neutral alias}.  Handoff names say who is malicious, so verifiers only appear by alias."""
    order = sorted(names, key=lambda n: hashlib.sha256(f"{salt}|{n}".encode()).hexdigest())
    return {n: f"client_{i:02d}" for i, n in enumerate(order)}


def choose_verifiers(eligible, count, model_sha256):
    """`count` of the eligible aliases (all of them if None), drawn from the hash of the model being judged.

    Anyone can repeat the draw, and it is fixed only once the model is.  A server that can retrain at will could
    still try many models to get a favourable draw; that is a stated limitation.
    """
    if not eligible:
        raise ValueError("no client is left to verify")
    if count is None or count >= len(eligible):
        return sorted(eligible)
    if count < 1:
        raise ValueError("at least one verifier is needed")
    return sorted(sorted(eligible, key=lambda a: hashlib.sha256(f"{model_sha256}|{a}".encode()).hexdigest())[:count])


class ClientData:
    """Each client's own local CIFAR-10 images (a fixed random sample), normalized as in CrowdGuard."""

    def __init__(self, client_train_indices, data_root, images_per_client=1000, train_set=None):
        if train_set is None:
            from torchvision import datasets
            train_set = datasets.CIFAR10(root=data_root, train=True, download=True)
        self.pixels, self.targets = train_set.data, train_set.targets
        self.indices, self.n = client_train_indices, images_per_client

    def get(self, name, alias):
        own = list(self.indices[name])
        seed = int(hashlib.sha256(f"verifier-data|{alias}".encode()).hexdigest()[:8], 16)
        order = torch.randperm(len(own), generator=torch.Generator().manual_seed(seed))[:self.n]
        chosen = [own[i] for i in order.tolist()]
        x = torch.from_numpy(self.pixels[chosen]).permute(0, 3, 1, 2).float() / 255.0
        x = (x - torch.tensor(MEAN).view(3, 1, 1)) / torch.tensor(STD).view(3, 1, 1)
        return x, torch.tensor([int(self.targets[i]) for i in chosen], dtype=torch.long)


def load_model(state, device):
    model = LightweightResNet18().to(device)
    model.load_state_dict(state)
    return model.eval()


def verdict(asr, clean_asr, tau_asr, delta):
    if asr < tau_asr:
        return CLEAN
    return RESIDUAL if asr >= clean_asr + delta else INCONCLUSIVE


class KnownTriggerCheck:
    name = "known_trigger"
    valid_protocol_result = False

    def __init__(self, trigger, tau_asr=0.60, delta=0.10):
        self.trigger = TriggerConfig(size=int(trigger["size"]), top=int(trigger["top"]), left=int(trigger["left"]),
                                     pattern=trigger["pattern"].float(), target_label=int(trigger["target_label"]))
        self.settings = {"check": self.name, "tau_asr": tau_asr, "delta": delta}

    @torch.no_grad()
    def _asr(self, model, x, y, device):
        x = torch.stack([apply_trigger(img, self.trigger) for img in x[y != self.trigger.target_label]])
        hits = sum(int((model(b.to(device)).argmax(1) == self.trigger.target_label).sum()) for b in x.split(500))
        return hits / len(x)

    def baseline(self, clean_model, x, y, device):
        return {"max_asr": self._asr(clean_model, x, y, device)}

    def vote(self, model, x, y, baseline, device):
        asr = self._asr(model, x, y, device)
        s = self.settings
        return verdict(asr, baseline["max_asr"], s["tau_asr"], s["delta"]), {"max_asr": asr}


class RecoveryCheck:
    """Adapter around baeraser/recovery.py, which lives on baeraser-branch and is imported, never modified."""

    name = "trigger_recovery"
    VOTES = {1: RESIDUAL, 0: CLEAN, None: INCONCLUSIVE}

    def __init__(self, baeraser_root, tau_asr=0.60, delta=0.10, seed=0, debug_locations=None, debug_labels=None,
                 num_workers=0):
        root = os.path.abspath(baeraser_root)
        if not os.path.isfile(os.path.join(root, "baeraser", "recovery.py")):
            raise FileNotFoundError(f"{root} is not a checkout of baeraser-branch (no baeraser/recovery.py)")
        if root not in sys.path:
            sys.path.insert(0, root)
        self.lib = importlib.import_module("baeraser.recovery")
        for what, ours, theirs in (("mean", MEAN, self.lib.CIFAR10_MEAN), ("std", STD, self.lib.CIFAR10_STD)):
            if any(abs(a - b) > 1e-6 for a, b in zip(ours, theirs)):
                raise ValueError(f"BAERASER normalizes with {what} {tuple(theirs)} but the models were trained with "
                                 f"{tuple(ours)}; its results would be meaningless.  Fix it on baeraser-branch.")
        self.config = self.lib.RecoveryConfig(tau_asr=tau_asr, delta_baseline=delta, num_workers=num_workers,
                                              candidate_locations=debug_locations, candidate_labels=debug_labels)
        self.valid_protocol_result = debug_locations is None and debug_labels is None
        self.seed = seed
        self.settings = {"check": self.name, "seed": seed, "valid_protocol_result": self.valid_protocol_result,
                         **json.loads(json.dumps(self.lib.asdict(self.config)))}

    def _loader(self, x, y):
        return DataLoader(TensorDataset(x, y), batch_size=self.config.verification_batch_size, shuffle=False)

    def baseline(self, clean_model, x, y, device):
        self.lib.seed_everything(self.seed)
        results = self.lib.recover_triggers(clean_model, self._loader(x, y), self.config, torch.device(device))
        return self.lib.summarize_recovery(results, self.config.tau_asr)

    def vote(self, model, x, y, baseline, device):
        self.lib.seed_everything(self.seed)
        out = self.lib.verify_client(model, None, self._loader(x, y), self.config, torch.device(device),
                                     clean_summary=baseline)
        return self.VOTES[out["vote_bit"]], {"max_asr": out["post_unlearning_max_asr"], "status": out["status"],
                                             "best": out["best_recovered"]}


class BaselineCache:
    """Clean-model results per verifier.  They depend only on the clean model, the images and the settings, so they
    are reused across tau steps and, with a file, across handoffs of the same seed."""

    def __init__(self, path=None):
        self.path, self.data = path, {}
        if path and os.path.exists(path):
            with open(path) as handle:
                self.data = json.load(handle)

    def get(self, check, clean_state, x, y, device):
        key = hashlib.sha256(json.dumps([check.settings, state_digest(clean_state), state_digest({"x": x, "y": y})],
                                        sort_keys=True).encode()).hexdigest()
        if key not in self.data:
            self.data[key] = check.baseline(load_model(clean_state, device), x, y, device)
            if self.path:
                tmp = self.path + ".tmp"
                with open(tmp, "w") as handle:
                    json.dump(self.data, handle)
                os.replace(tmp, self.path)
        return self.data[key]
