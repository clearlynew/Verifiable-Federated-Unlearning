"""Commit-reveal vote on the unlearned model theta_U, and its tally.

Every verifier casts one of three votes:

    clean          no trigger was recovered under the protocol (NOT a proof that no backdoor exists)
    residual       evidence of a residual backdoor
    inconclusive   the check could not decide

The hashing is CrowdGuard's commit_reveal.py, unchanged.  That module commits to a list of 0/1 values, one per
"candidate"; here the candidates are the three choices and a vote is one-hot, e.g. residual = [0, 1, 0].  This
avoids the clash between CrowdGuard (1 = benign) and BAERASER (1 = backdoor): votes are named, never bare bits.

Every commitment is bound to a context string holding the SHA-256 of the exact model being judged and of the
protocol settings, and to the step of the remediation loop, so a vote cannot be replayed for another model.

Tally: only valid reveals count.  Let E be the number of verifiers asked and C the valid clean + residual votes.
If C <= E * min_conclusive the outcome is inconclusive; otherwise the choice with more than half of C wins, and a
tie is inconclusive.

Limits (as in CrowdGuard): a single-process simulation; votes are binding and the tally is recomputable, but
nothing forces a verifier to vote honestly, and a hash commitment is not a signature.
"""

import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "CrowdGuard"))

import commit_reveal as cr  # noqa: E402

CLEAN, RESIDUAL, INCONCLUSIVE = CHOICES = ("clean", "residual", "inconclusive")
SCHEME = "vfu-verification-v1"


def state_digest(state):
    """SHA-256 of a state_dict: names, dtypes, shapes and exact values, independent of key order."""
    h = hashlib.sha256()
    for key in sorted(state):
        t = state[key].detach().cpu().contiguous()
        h.update(f"{key}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def make_context(model_sha256, protocol):
    settings = json.dumps(protocol, sort_keys=True, separators=(",", ":"))
    return f"{SCHEME}|model={model_sha256}|protocol={hashlib.sha256(settings.encode()).hexdigest()}"


def encode(choice):
    if choice not in CHOICES:
        raise ValueError(f"vote must be one of {CHOICES}, got {choice!r}")
    return [int(choice == c) for c in CHOICES]


def decode(votes):
    """The choice of a one-hot vote, or None if it does not name exactly one choice."""
    return CHOICES[list(votes).index(1)] if sum(votes) == 1 else None


def commit(choice, step, verifier, context):
    """Return (public commitment, private reveal)."""
    votes, nonce = encode(choice), cr.new_nonce()
    return (cr.make_commitment(votes, step, verifier, list(CHOICES), nonce, context),
            {"votes": votes, "nonce": nonce})


def check_reveals(commitments, reveals, verifiers, step, context):
    """Return (status per verifier, choice per verifier whose reveal is valid)."""
    status, choices = {}, {}
    for v in verifiers:
        ok, status[v] = cr.verify_reveal(commitments.get(v), reveals.get(v), step, v, list(CHOICES), context)
        if ok:
            choice = decode(reveals[v]["votes"])
            if choice is None:
                status[v] = cr.STATUS_MALFORMED
            else:
                choices[v] = choice
    return status, choices


def tally(choices, num_eligible, min_conclusive=0.5):
    """Tally rule from the module docstring.  `choices` holds the valid votes only."""
    if num_eligible < 1 or len(choices) > num_eligible:
        raise ValueError("num_eligible must be at least 1 and at least the number of votes")
    if not 0 <= min_conclusive < 1:
        raise ValueError("min_conclusive must be in [0, 1)")
    counts = {c: sum(v == c for v in choices.values()) for c in CHOICES}
    conclusive = counts[CLEAN] + counts[RESIDUAL]
    if conclusive <= num_eligible * min_conclusive:
        outcome, reason = INCONCLUSIVE, "too few conclusive votes"
    elif counts[CLEAN] == counts[RESIDUAL]:
        outcome, reason = INCONCLUSIVE, "tie"
    else:
        outcome = RESIDUAL if counts[RESIDUAL] > counts[CLEAN] else CLEAN
        reason = "majority of the conclusive votes"
    return {"outcome": outcome, "reason": reason, "counts": counts, "eligible": num_eligible,
            "valid": len(choices), "min_conclusive": min_conclusive}


def hold_vote(votes, step, context, min_conclusive=0.5, tamper=None):
    """Run commit, close, reveal and tally for {verifier: choice}.  Returns a record audit() can recheck.

    `tamper(commitments, reveals)` is for tests: it may modify both after the commit phase has closed.
    """
    verifiers = sorted(votes)
    commitments, private = {}, {}
    for v in verifiers:                                             # 1. commit: only hashes are published
        commitments[v], private[v] = commit(votes[v], step, v, context)
    digest = cr.commitment_digest(commitments, step, context)       # 2. close: the list is now fixed
    published = dict(commitments)
    reveals = {v: private[v] for v in verifiers if published.get(v) == commitments[v]}   # 3. reveal
    if tamper:
        tamper(published, reveals)
    status, choices = check_reveals(published, reveals, verifiers, step, context)        # 4. verify and tally
    return {"scheme": SCHEME, "step": step, "context": context, "verifiers": verifiers,
            "commitments": published, "commitment_digest": digest, "reveals": reveals,
            "status": status, "choices": choices, "tally": tally(choices, len(verifiers), min_conclusive)}


def audit(record, model_sha256=None, protocol=None, expected_verifiers=None):
    """Recompute a vote record from its published parts.  Returns a list of problems (empty = consistent).

    A record alone cannot show that somebody was left out before the vote.  Pass `expected_verifiers`, worked out
    independently of the record (see run_pipeline.audit_report), to check that exactly those clients were admitted.
    """
    problems = []
    step, context, verifiers = record["step"], record["context"], record["verifiers"]
    if len(set(verifiers)) != len(verifiers):
        problems.append("a verifier is listed twice")
    if expected_verifiers is not None and set(verifiers) != set(expected_verifiers):
        missing, extra = sorted(set(expected_verifiers) - set(verifiers)), sorted(set(verifiers) - set(expected_verifiers))
        problems.append(f"the voters are not the ones who had to vote (missing: {missing}, not eligible: {extra})")
    if model_sha256 is not None and context != make_context(model_sha256, protocol):
        problems.append("the votes are bound to a different model or protocol")
    if cr.commitment_digest(record["commitments"], step, context) != record["commitment_digest"]:
        problems.append("the commitment list was changed after it was closed")
    status, choices = check_reveals(record["commitments"], record["reveals"], verifiers, step, context)
    if status != record["status"] or choices != record["choices"]:
        problems.append("the recorded reveal checks do not match the published data")
    if tally(choices, len(verifiers), record["tally"]["min_conclusive"]) != record["tally"]:
        problems.append("the recorded tally does not match the valid votes")
    return problems
