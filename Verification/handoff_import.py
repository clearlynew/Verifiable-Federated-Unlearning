"""Puts the sibling CrowdGuard/ and Unlearning/ folders on the path and re-exports what this stage uses."""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _folder in ("Unlearning", "CrowdGuard"):
    _path = os.path.join(_ROOT, _folder)
    if _path not in sys.path:
        sys.path.insert(0, _path)

from handoff_utils import select_final_m  # noqa: E402,F401


def is_delayed_enforcement(handoff):
    """True for a run where filtering started late (the reserved test rows 10 and 11).

    Older handoffs do not record the aggregation mode in their config, so the rounds themselves are checked too:
    some rounds drop flagged clients while others keep them.
    """
    config = handoff.get("config", {})
    if config.get("aggregation_mode") == "hybrid_filter" and config.get("filter_start_round", 0) > 0:
        return True
    dropped = kept = False
    for rec in handoff["round_history"]:
        aggregated = rec.get("aggregated_clients")
        if aggregated is None or rec.get("aggregation_fallback_all"):
            continue
        dropped |= bool(set(rec["updates"]) - set(aggregated))
        kept |= bool(set(rec["detected_clients"]) & set(aggregated))
    return dropped and kept
