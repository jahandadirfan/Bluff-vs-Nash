"""What each move is worth: the mover's expected payoff for every (infoset, action) pair.

Both functions value taking ``a`` at information set ``I``, given that ``I`` was reached, with the
histories in ``I`` weighted by how likely the others and chance made each one:

- ``action_values``: everyone (the mover included) follows ``sigma`` afterwards.
- ``best_response_action_values``: the others follow ``sigma``, and the mover plays the best
  response to them afterwards. This is what the move is truly worth against ``sigma``.

Phase 6 grades decisions with the second against the equilibrium: ``max_a Q(I, a) - Q(I, chosen)``
is the value a decision gave up. The first would be distorted where the equilibrium never goes:
CFR's own later moves there were never optimised, so a sound move could look like a blunder.
"""

import numpy as np

from bluffnash.solvers.best_response import best_response_pair_totals, node_values, reaches
from bluffnash.solvers.tree import F64, I32, GameTree


def action_values(tree: GameTree, sigma: F64) -> F64:
    """``q`` per pair, in game payoff units for the mover. NaN where the others and chance never
    reach the information set (its histories have zero weight, so its values are undefined)."""
    v0 = node_values(tree, sigma)
    weight, pairs, sign = _edge_weights(tree, sigma)
    child = np.nonzero(tree.parent >= 0)[0]
    num = np.bincount(pairs, weight * sign * v0[child], minlength=tree.num_pairs)
    return _normalise(num, np.bincount(pairs, weight, minlength=tree.num_pairs))


def best_response_action_values(tree: GameTree, sigma: F64) -> F64:
    """``Q`` per pair: the mover's value of the move when it best-responds to ``sigma`` afterwards.
    NaN where the others and chance never reach the information set."""
    weight, pairs, _ = _edge_weights(tree, sigma)
    num = best_response_pair_totals(tree, sigma, 0) + best_response_pair_totals(tree, sigma, 1)
    return _normalise(num, np.bincount(pairs, weight, minlength=tree.num_pairs))


def _edge_weights(tree: GameTree, sigma: F64) -> tuple[F64, I32, F64]:
    """Per edge (non-root node): the others' reach x chance at its parent, its pair, and +1/-1 for
    the parent's mover (player 0's payoff is stored, player 1 gets the negative)."""
    own = reaches(tree, sigma)
    child = np.nonzero(tree.parent >= 0)[0]
    par = tree.parent[child]
    mover = tree.player[par]
    others = np.where(mover == 0, own[1][par], own[0][par])
    return others * tree.chance[par], tree.pair[child], np.where(mover == 0, 1.0, -1.0)


def _normalise(num: F64, den: F64) -> F64:
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
