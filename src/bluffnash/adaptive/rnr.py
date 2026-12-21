"""Restricted Nash response (Johanson, Zinkevich and Bowling 2007): exploit a model, but safely.

The exploiter solves a modified game. Before each game, chance secretly decides who the opponent
is: with probability ``weight`` it is the *model* (a fixed strategy, our guess at how the real
opponent plays); otherwise it is a free opponent that plays to beat the exploiter. The exploiter
can't tell which it faces, so its equilibrium strategy in this game:

- at ``weight = 0`` is an ordinary equilibrium (unbeatable, gains nothing extra);
- at ``weight = 1`` is the best reply to the model (most profit, and as exploitable as it gets);
- in between, trades profit against the model for worst-case safety, and the trade is
  efficient: a little safety buys a lot of profit, so small weights already capture most gains.

It is solved with the same array CFR+ as the equilibrium. Only the exploiter's counterfactual
values change: they mix the two copies of the game, weighted by ``weight``. The exploiter's own
reach is the same in both copies, since it can't see which one it is in.
"""

import numpy as np

from bluffnash.solvers.best_response import best_response_value, game_value, node_values, reaches
from bluffnash.solvers.cfr import CFRPlus
from bluffnash.solvers.tree import F64, GameTree


class RestrictedNashResponse(CFRPlus):
    """Exploiter in ``seat``. Regrets carry over between ``solve`` calls (a warm start), so a
    small change to the model or weight needs only a few iterations to re-converge."""

    def __init__(self, tree: GameTree, seat: int) -> None:
        if seat not in (0, 1):
            raise ValueError("seat must be 0 or 1")
        super().__init__(tree)
        self.seat = seat

    def solve(self, model: F64, weight: float, iterations: int) -> F64:
        """The exploiter's strategy (its seat's pairs; the free opponent's elsewhere)."""
        if not 0.0 <= weight <= 1.0:
            raise ValueError(f"weight must be in [0, 1], got {weight}")
        if iterations < 1:
            raise ValueError("iterations must be at least 1")
        self.strategy_sum = np.zeros(self.tree.num_pairs)
        self.iterations = 0
        me, opp = self.seat, 1 - self.seat
        opp_pairs = self.tree.pair_player == opp
        for _ in range(iterations):
            self.iterations += 1
            fixed = np.where(opp_pairs, model, self.sigma)
            free_reach = reaches(self.tree, self.sigma)
            self._accumulate_average(me, free_reach[me], weight=float(self.iterations))
            cfv = self._mixed_values(me, fixed, free_reach, weight)
            self._apply_regrets(me, cfv)
            self._regret_matching(me)
            # the free opponent plays the ordinary game against the exploiter's new strategy
            reach = reaches(self.tree, self.sigma)
            self._accumulate_average(opp, reach[opp], weight=float(self.iterations))
            self._update_regrets(opp, reach[me], node_values(self.tree, self.sigma))
            self._regret_matching(opp)
        return self.average_policy()

    def _mixed_values(self, me: int, fixed: F64, free_reach: tuple[F64, F64], weight: float) -> F64:
        opp = 1 - me
        cfv = np.zeros(self.tree.num_pairs)
        if weight > 0.0:
            fixed_reach = reaches(self.tree, fixed)[opp]
            cfv += weight * self._counterfactual_values(
                me, fixed_reach, node_values(self.tree, fixed)
            )
        if weight < 1.0:
            cfv += (1.0 - weight) * self._counterfactual_values(
                me, free_reach[opp], node_values(self.tree, self.sigma)
            )
        return cfv


def combine_seats(tree: GameTree, seat0: F64, seat1: F64) -> F64:
    """One strategy for both seats: seat 0's pairs from ``seat0``, seat 1's from ``seat1``."""
    return np.where(tree.pair_player == 0, seat0, seat1)


def seat_values(tree: GameTree, sigma: F64, opponent: F64, seat: int) -> tuple[float, float]:
    """For ``sigma`` playing ``seat``: (its value against a best-replying opponent, its value
    against ``opponent``), in game payoffs for that seat."""
    worst = -best_response_value(tree, sigma, 1 - seat)
    both = np.where(tree.pair_player == seat, sigma, opponent)
    value = game_value(tree, both)
    return worst, value if seat == 0 else -value
