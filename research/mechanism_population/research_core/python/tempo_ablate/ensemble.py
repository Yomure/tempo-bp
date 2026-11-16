"""Small TEMPO-BP ensembles with minimum-prior-cost selection."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .decoder import TempoBP, TempoParams


class TempoEnsemble:
    """Members decode the same syndrome independently; among the converged
    outputs the one of minimum weight (`prior_cost`) wins, ties going to the
    earlier member. If no member converged, the first member's output is returned.

    `member_iter` is the iteration bound of every member, e.g. 18080 // S.
    """

    def __init__(
        self,
        check_matrix,
        error_priors,
        members: Sequence[TempoParams],
        member_iter: int,
        seed: int = 0,
    ):
        if not members:
            raise ValueError("an ensemble needs at least one member")
        self.member_iter = int(member_iter)
        self.members = [
            TempoBP(check_matrix, error_priors, m, total_iter=self.member_iter, seed=seed)
            for m in members
        ]

    def decode_batch(self, syndromes, shots=None, shot_offset: int = 0) -> dict:
        outs = [m.decode_batch(syndromes, shots, shot_offset) for m in self.members]
        valid = np.stack([o["valid"] for o in outs])
        cost = np.stack([o["prior_cost"] for o in outs])
        iterations = np.stack([o["iterations"] for o in outs])
        winner = np.argmin(np.where(valid, cost, np.inf), axis=0)
        winner = np.where(valid.any(axis=0), winner, 0)
        col = np.arange(valid.shape[1])
        decoding = np.stack([o["decoding"] for o in outs])[winner, col]
        return {
            "decoding": decoding,
            "valid": valid[winner, col],
            "prior_cost": cost[winner, col],
            "winner": winner,
            # Latency in iterations with all members running in parallel.
            "depth": iterations.max(axis=0),
            "member_valid": valid,
            "member_iterations": iterations,
        }
