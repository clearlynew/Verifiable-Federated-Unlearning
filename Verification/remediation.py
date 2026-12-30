"""Verification-guided remediation: the tau loop (phase D of the v3 architecture).

    unlearn M(tau) -> verify -> vote
        clean         accept theta_U
        residual      lower tau one step, widen M from the stored detection counts, unlearn again
        inconclusive  stop without accepting: there is no evidence to act on in either direction

Every attempt restarts from the pre-unlearning model theta_k, never from a previous theta_U.  A tau step that does
not change M is skipped, because it would only repeat the same unlearning.

Lowering tau can only help when an attacker is missing from M.  If the vote still says residual at the lowest tau,
the optional `kd_retries` (a preset list of KD settings, fixed in advance) are tried on the last M.  If those fail
too, the result is "unresolved": reported as such, never accepted.

The functions here never see the ground truth.
"""

from handoff_import import select_final_m
from verification_vote import CLEAN, RESIDUAL

DEFAULT_TAUS = (0.5, 0.4, 0.3)

ACCEPTED, UNRESOLVED, STOPPED_INCONCLUSIVE = "accepted", "unresolved", "inconclusive"


def plan_attempts(round_history, taus=DEFAULT_TAUS, kd_retries=()):
    """The attempts in order: [{"tau", "M", "kd"}], plus the tau steps skipped because M did not change."""
    taus = list(taus)
    if not taus or any(b >= a for a, b in zip(taus, taus[1:])):
        raise ValueError("taus must be a non-empty, strictly decreasing list")
    attempts, skipped = [], []
    for tau in taus:
        M = select_final_m(round_history, "frequency", tau)
        if attempts and M == attempts[-1]["M"]:
            skipped.append(tau)
        else:
            attempts.append({"tau": tau, "M": M, "kd": {}})
    last = attempts[-1]
    if last["M"]:                                      # with an empty M nothing is distilled, so nothing to retry
        attempts += [{"tau": last["tau"], "M": last["M"], "kd": dict(kd)} for kd in kd_retries]
    return attempts, skipped


def remediate(round_history, unlearn, verify, taus=DEFAULT_TAUS, kd_retries=()):
    """Run the loop.

    unlearn(M, kd) -> theta_U state_dict
    verify(theta_U, M, step) -> a vote record (verification_vote.hold_vote)

    Returns {"status", "theta_u", "M", "excluded", "steps", "skipped_taus"}.  theta_u is the last model tried; only
    status "accepted" means it passed.
    """
    attempts, skipped = plan_attempts(round_history, taus, kd_retries)
    steps, status, theta_u = [], UNRESOLVED, None
    for step, attempt in enumerate(attempts):
        theta_u = unlearn(attempt["M"], attempt["kd"])
        vote = verify(theta_u, attempt["M"], step)
        steps.append({"step": step, **attempt, "vote": vote})
        outcome = vote["tally"]["outcome"]
        if outcome == CLEAN:
            status = ACCEPTED
            break
        if outcome != RESIDUAL:
            status = STOPPED_INCONCLUSIVE
            break
    M = steps[-1]["M"]
    return {"status": status, "theta_u": theta_u, "M": M, "excluded": M if status == ACCEPTED else [],
            "steps": steps, "skipped_taus": skipped}
