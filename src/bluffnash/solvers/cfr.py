"""CFR+ on a ``GameTree``, vectorised over the whole tree.

Counterfactual regret minimisation, in one paragraph: at each information set, keep a running
"regret" per action, meaning how much better that action would have done than the current mix,
weighted by how likely the opponent and chance were to reach that spot. Play each action in
proportion to its positive regret (regret matching). The *average* strategy over iterations
converges to a Nash equilibrium in two-player zero-sum games.

CFR+ (Tammelin 2014) changes three things, each making it converge much faster in practice:
  - regrets are floored at zero after every update, so an action that was bad early can recover
    quickly once it becomes good;
  - players update alternately (player 0, then player 1 using player 0's new strategy);
  - the average strategy weights iteration t by t, so early random play fades out.
"""

import numpy as np

from bluffnash.solvers.best_response import node_values, reaches
from bluffnash.solvers.tree import F64, GameTree


class CFRPlus:
    def __init__(self, tree: GameTree) -> None:
        self.tree = tree
        self.iterations = 0
        self.regret = np.zeros(tree.num_pairs)
        self.strategy_sum = np.zeros(tree.num_pairs)
        self.sigma: F64 = tree.uniform_policy()
        self._uniform = tree.uniform_policy()
        pair_player = tree.pair_player
        self._pairs_of = (pair_player == 0, pair_player == 1)
        has_parent = tree.parent >= 0
        mover = np.where(has_parent, tree.player[np.maximum(tree.parent, 0)], -1)
        self._edges_of = tuple(np.nonzero(has_parent & (mover == p))[0] for p in (0, 1))
        self._decisions_of = tuple(np.nonzero(tree.player == p)[0] for p in (0, 1))

    def iterate(self, n: int = 1) -> None:
        for _ in range(n):
            self.iterations += 1
            for p in (0, 1):
                reach = reaches(self.tree, self.sigma)
                values = node_values(self.tree, self.sigma)
                self._accumulate_average(p, reach[p], weight=float(self.iterations))
                self._update_regrets(p, reach[1 - p], values)
                self._regret_matching(p)

    def current_policy(self) -> F64:
        return self.sigma.copy()

    def average_policy(self) -> F64:
        t = self.tree
        totals = np.bincount(t.pair_infoset, self.strategy_sum, minlength=t.num_infosets)
        denom = totals[t.pair_infoset]
        safe = np.where(denom > 0, denom, 1.0)
        return np.where(denom > 0, self.strategy_sum / safe, self._uniform)

    # -- internals --

    def _update_regrets(self, p: int, opp_reach: F64, values: F64) -> None:
        self._apply_regrets(p, self._counterfactual_values(p, opp_reach, values))

    def _counterfactual_values(self, p: int, opp_reach: F64, values: F64) -> F64:
        """Per pair of player p: sum over its histories of opponent reach x chance x p's value."""
        t = self.tree
        edges = self._edges_of[p]
        parents = t.parent[edges]
        sign = 1.0 if p == 0 else -1.0
        weights = opp_reach[parents] * t.chance[parents] * sign * values[edges]
        cfv: F64 = np.bincount(t.pair[edges], weights, minlength=t.num_pairs)
        return cfv

    def _apply_regrets(self, p: int, cfv: F64) -> None:
        t = self.tree
        expected = np.bincount(t.pair_infoset, self.sigma * cfv, minlength=t.num_infosets)
        instant = cfv - expected[t.pair_infoset]
        mine = self._pairs_of[p]
        self.regret[mine] = np.maximum(self.regret[mine] + instant[mine], 0.0)

    def _accumulate_average(self, p: int, own_reach: F64, weight: float) -> None:
        # reach_at sums own reach over every history in the infoset, i.e. |I| x pi_p(I). The
        # factor |I| is constant per infoset and cancels in average_policy; strategy_sum is only
        # meaningful after that normalisation.
        t = self.tree
        nodes = self._decisions_of[p]
        reach_at = np.bincount(t.infoset[nodes], own_reach[nodes], minlength=t.num_infosets)
        mine = self._pairs_of[p]
        self.strategy_sum[mine] += weight * self.sigma[mine] * reach_at[t.pair_infoset[mine]]

    def _regret_matching(self, p: int) -> None:
        t = self.tree
        positive = np.maximum(self.regret, 0.0)
        totals = np.bincount(t.pair_infoset, positive, minlength=t.num_infosets)[t.pair_infoset]
        matched = np.where(totals > 0, positive / np.where(totals > 0, totals, 1.0), self._uniform)
        mine = self._pairs_of[p]
        self.sigma[mine] = matched[mine]
