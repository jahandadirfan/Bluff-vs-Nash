"""Reach probabilities, expected values, best responses and exploitability on a ``GameTree``.

All functions take a strategy ``sigma``: an array over (infoset, action) pairs, summing to 1 within
each information set. Every pass walks the tree one depth level at a time with array operations.
"""

import numpy as np

from bluffnash.solvers.tree import F64, GameTree


def reaches(tree: GameTree, sigma: F64) -> tuple[F64, F64]:
    """Each player's own contribution to the probability of reaching each node.

    ``reach[q][h]`` is the product of player q's action probabilities on the path to h. Chance
    is kept separate in ``tree.chance``; the full reach is ``reach[0] * reach[1] * chance``.
    """
    r = (np.ones(tree.num_nodes), np.ones(tree.num_nodes))
    for d in range(1, tree.num_levels):
        sl = tree.level(d)
        par = tree.parent[sl]
        prob = sigma[tree.pair[sl]]
        mover = tree.player[par]
        for q in (0, 1):
            r[q][sl] = r[q][par] * np.where(mover == q, prob, 1.0)
    return r


def node_values(tree: GameTree, sigma: F64) -> F64:
    """Player 0's expected payoff from each node onward when both players follow ``sigma``."""
    v = tree.utility.copy()
    for d in range(tree.num_levels - 1, 0, -1):
        sl, above = tree.level(d), tree.level(d - 1)
        contrib = sigma[tree.pair[sl]] * v[sl]
        v[above] += np.bincount(
            tree.parent[sl] - above.start, contrib, minlength=above.stop - above.start
        )
    return v


def game_value(tree: GameTree, sigma: F64) -> float:
    """Player 0's expected payoff over all deals."""
    roots = tree.level(0)
    return float((tree.chance[roots] * node_values(tree, sigma)[roots]).sum())


def best_response_value(tree: GameTree, sigma: F64, player: int) -> float:
    """Expected payoff of ``player``'s best response to the opponent playing ``sigma``.

    Works bottom-up with u(h) = (opponent reach x chance at h) x (value of h for the responder).
    At an opponent node u sums over children (their probabilities are already in the reach). At the
    responder's information set I it picks the action a maximising sum_{h in I} u(child(h, a)),
    which is the best response because every history in I is equally the responder's possibility.
    Perfect recall puts all of I's histories at the same depth, so one level pass decides I.
    """
    return _best_response(tree, sigma, player)[0]


def best_response_pair_totals(tree: GameTree, sigma: F64, player: int) -> F64:
    """For each of ``player``'s pairs (I, a): sum over histories h in I of opponent reach x chance
    x the responder's value after a, when the responder best-responds from then on. Zero for the
    opponent's pairs. Divided by I's total opponent reach x chance, it is the value of playing a
    at I and best-responding afterwards (``solvers.values.best_response_action_values``)."""
    return _best_response(tree, sigma, player)[1]


def _best_response(tree: GameTree, sigma: F64, player: int) -> tuple[float, F64]:
    opp = 1 - player
    r_opp = reaches(tree, sigma)[opp]
    sign = 1.0 if player == 0 else -1.0
    u = np.where(tree.player < 0, r_opp * tree.chance * sign * tree.utility, 0.0)
    first = tree.infoset_first_pair
    pair_ids = np.arange(tree.num_pairs)
    pair_totals = np.zeros(tree.num_pairs)
    for d in range(tree.num_levels - 1, 0, -1):
        sl, above = tree.level(d), tree.level(d - 1)
        par, child_u, prs = tree.parent[sl], u[sl], tree.pair[sl]
        size = above.stop - above.start
        mine = tree.player[par] == player
        acc = np.zeros(size)
        acc += np.bincount(par[~mine] - above.start, child_u[~mine], minlength=size)
        if mine.any():
            totals = np.bincount(prs[mine], child_u[mine], minlength=tree.num_pairs)
            pair_totals += totals
            best_total = np.maximum.reduceat(totals, first)
            is_best = totals == best_total[tree.pair_infoset]
            best_pair = np.minimum.reduceat(np.where(is_best, pair_ids, tree.num_pairs), first)
            take = prs[mine] == best_pair[tree.pair_infoset[prs[mine]]]
            acc += np.bincount(par[mine][take] - above.start, child_u[mine][take], minlength=size)
        u[above] += acc
    return float(u[tree.level(0)].sum()), pair_totals


def exploitability(tree: GameTree, sigma: F64) -> float:
    """Average best-response gain over both seats (OpenSpiel's definition for zero-sum games).

    Zero means no strategy can beat ``sigma`` on average; units are game payoffs (+1 win, -1 loss).
    """
    return (best_response_value(tree, sigma, 0) + best_response_value(tree, sigma, 1)) / 2.0
