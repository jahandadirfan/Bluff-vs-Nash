"""An imitation of a recorded player: a full strategy built from its logged decisions, for free.

The exploiter needs opponents to practise on. Playing the real LLM costs money per move, so we
build a stand-in from the moves it already made (Haiku: 3,958 decisions at 435 information sets).

- **Where the player was seen**, the imitation plays its observed frequencies, smoothed by one
  pseudo-count of the back-off below.
- **Elsewhere** it backs off to the player's habits in similar spots: its call rate and its lie rate
  (when honesty was possible) in cells of public features, from the finest cell with enough data up
  to the player's overall rate. Within "lie" or "honest" it picks among the moves uniformly.

The back-off is deliberately unlike the exploiter's opponent model (which tilts the equilibrium,
``adaptive.model``), so the exploiter is not tested against a copy of its own assumptions.
"""

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from bluffnash.adaptive.features import InfosetFeatures, infoset_features
from bluffnash.engine.actions import action_from_dict
from bluffnash.solvers.tree import F64, GameTree
from bluffnash.spiel.minibluff import ActionCodec

MIN_CELL = 5
"""Observations a feature cell needs before its rate is trusted over the coarser cell's."""
PRIOR_STRENGTH = 1.0
"""Pseudo-counts of the back-off added to a seen information set's counts."""


def clone_policy(tree: GameTree, rows: Iterable[dict[str, Any]]) -> F64:
    """The imitation, as a strategy over ``tree``'s pairs (both seats)."""
    counts = _choice_counts(tree, rows)
    feats = infoset_features(tree)
    backoff = _backoff(tree, feats, counts)
    seen = np.bincount(tree.pair_infoset, counts, minlength=tree.num_infosets)
    sigma: F64 = (counts + PRIOR_STRENGTH * backoff) / (seen + PRIOR_STRENGTH)[tree.pair_infoset]
    return sigma


def _choice_counts(tree: GameTree, rows: Iterable[dict[str, Any]]) -> F64:
    index = {key: i for i, key in enumerate(tree.infoset_keys)}
    codec = ActionCodec(tree.config)
    counts = np.zeros(tree.num_pairs)
    for row in rows:
        if row.get("valid") is False:
            continue  # a fallback move after failed answers: chosen at random, not by the player
        infoset = index.get(row["infoset"])
        if infoset is None:
            raise ValueError(f"information set {row['infoset']!r} is not in the game tree")
        action = codec.encode(action_from_dict(row["action"]))
        lo = int(tree.infoset_first_pair[infoset])
        hi = lo + int(tree.infoset_num_actions[infoset])
        match = np.nonzero(tree.pair_action[lo:hi] == action)[0]
        if len(match) != 1:
            raise ValueError(f"move {row['action']} is not legal at {row['infoset']!r}")
        counts[lo + int(match[0])] += 1
    return counts


def _backoff(tree: GameTree, f: InfosetFeatures, counts: F64) -> F64:
    n = tree.num_infosets
    total = np.bincount(tree.pair_infoset, counts, minlength=n)
    called = np.bincount(tree.pair_infoset, counts * tree.pair_is_challenge, minlength=n)
    lied = np.bincount(tree.pair_infoset, counts * tree.pair_is_lie, minlength=n)
    pile = np.minimum(f.pile, 3).astype(np.int64)
    own, opp = f.own_cards.astype(np.int64), f.opp_cards.astype(np.int64)
    calls = f.challenge
    voluntary = ~f.challenge & ~f.forced
    call_rate = _cell_rate(
        calls,
        called,
        total,
        [(f.certain_lie, pile, own, opp), (f.certain_lie, pile), (f.certain_lie,), ()],
    )
    lie_rate = _cell_rate(voluntary, lied, total, [(pile, own, opp), (pile, own), (pile,), ()])
    q, lie = call_rate[tree.pair_infoset], lie_rate[tree.pair_infoset]
    at_call = calls[tree.pair_infoset]
    play_prob = np.where(tree.pair_is_lie, lie, 1.0 - lie)
    group_prob = np.where(tree.pair_is_challenge, q, np.where(at_call, 1.0 - q, play_prob))
    group = np.where(tree.pair_is_challenge, 0, np.where(tree.pair_is_lie, 1, 2))
    return _spread(tree, group, np.where(f.forced[tree.pair_infoset], 1.0, group_prob))


def _cell_rate(
    eligible: npt.NDArray[np.bool_],
    hits: F64,
    total: F64,
    levels: Sequence[tuple[npt.NDArray[Any], ...]],
) -> F64:
    """Per information set: hits / total pooled over its cell at the finest level with at least
    ``MIN_CELL`` observations among ``eligible`` sets (the last level, ``()``, pools them all)."""
    rate = np.full(len(eligible), 0.5)
    decided = ~eligible
    for keys in levels:
        cell = _cell_ids(keys, len(eligible))
        size = int(cell.max()) + 1
        n = np.bincount(cell, np.where(eligible, total, 0.0), minlength=size)
        h = np.bincount(cell, np.where(eligible, hits, 0.0), minlength=size)
        use = ~decided & ((n[cell] >= MIN_CELL) | (len(keys) == 0))
        rate = np.where(use & (n[cell] > 0), h[cell] / np.maximum(n[cell], 1.0), rate)
        decided |= use
    return rate


def _cell_ids(keys: tuple[npt.NDArray[Any], ...], n: int) -> npt.NDArray[np.int64]:
    if not keys:
        return np.zeros(n, dtype=np.int64)
    stacked = np.stack([np.asarray(k, dtype=np.int64) for k in keys], axis=1)
    _, ids = np.unique(stacked, axis=0, return_inverse=True)
    return ids.reshape(-1).astype(np.int64)


def _spread(tree: GameTree, group: npt.NDArray[np.int64], group_prob: F64) -> F64:
    """Split each group's probability evenly over its moves, then renormalise per information
    set (a group with no legal move gives its share to the others)."""
    key = tree.pair_infoset.astype(np.int64) * 3 + group
    size = np.bincount(key, minlength=tree.num_infosets * 3)[key]
    weight = group_prob / size
    sums = np.bincount(tree.pair_infoset, weight, minlength=tree.num_infosets)[tree.pair_infoset]
    uniform = tree.uniform_policy()
    out: F64 = np.where(sums > 0, weight / np.where(sums > 0, sums, 1.0), uniform)
    return out
