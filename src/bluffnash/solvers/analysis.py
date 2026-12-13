"""Summary statistics of a strategy: the equilibrium numbers LLM behaviour is compared against.

Every rate is weighted by how often its decision point is reached when both players follow
``sigma`` (reach of both players x chance). A rare spot counts little, as it would in real play.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from bluffnash.solvers.best_response import reaches
from bluffnash.solvers.tree import F64, GameTree

PLAY, CHALLENGE_PHASE = 0, 1


@dataclass(frozen=True)
class Rate:
    rate: float
    """Reach-weighted probability of the action (NaN if the situation is never reached)."""
    weight: float
    """Expected number of such decisions per game (can exceed 1: a game may pass several)."""


def _infoset_prob(tree: GameTree, sigma: F64, mask: npt.NDArray[np.bool_]) -> F64:
    """Per information set: total probability of the pairs selected by ``mask``."""
    return np.bincount(tree.pair_infoset, sigma * mask, minlength=tree.num_infosets)


def node_weights(tree: GameTree, sigma: F64) -> F64:
    r0, r1 = reaches(tree, sigma)
    return r0 * r1 * tree.chance


def _rate(weights: F64, prob: F64, nodes: npt.NDArray[np.bool_]) -> Rate:
    w = float(weights[nodes].sum())
    if w <= 0.0:
        return Rate(float("nan"), 0.0)
    return Rate(float((weights[nodes] * prob[nodes]).sum() / w), w)


def bluff_rate(
    tree: GameTree,
    sigma: F64,
    player: int | None = None,
    extra: npt.NDArray[np.bool_] | None = None,
    weights: F64 | None = None,
) -> Rate:
    """P(lie) at play decisions where an honest play exists (voluntary bluffs)."""
    lie = _infoset_prob(tree, sigma, tree.pair_is_lie)
    prob = np.where(tree.infoset >= 0, lie[np.maximum(tree.infoset, 0)], 0.0)
    nodes = (tree.node_phase == PLAY) & ~tree.node_forced
    if player is not None:
        nodes &= tree.player == player
    if extra is not None:
        nodes &= extra
    w = node_weights(tree, sigma) if weights is None else weights
    return _rate(w, prob, nodes)


def call_rate(
    tree: GameTree,
    sigma: F64,
    player: int | None = None,
    claim_lie: bool | None = None,
    certain: bool | None = None,
    extra: npt.NDArray[np.bool_] | None = None,
    weights: F64 | None = None,
) -> Rate:
    """P(challenge) at challenge decisions, optionally split by whether the claim is a lie and
    whether the caller's own hand proves it (``certain``)."""
    ch = _infoset_prob(tree, sigma, tree.pair_is_challenge)
    prob = np.where(tree.infoset >= 0, ch[np.maximum(tree.infoset, 0)], 0.0)
    nodes = tree.node_phase == CHALLENGE_PHASE
    if player is not None:
        nodes &= tree.player == player
    if claim_lie is not None:
        nodes &= tree.node_claim_lie == claim_lie
    if certain is not None:
        nodes &= tree.node_certain_lie == certain
    if extra is not None:
        nodes &= extra
    w = node_weights(tree, sigma) if weights is None else weights
    return _rate(w, prob, nodes)


def summary(tree: GameTree, sigma: F64) -> dict[str, Rate]:
    """The headline table: bluffing and calling per seat, plus calls split by truth."""
    w = node_weights(tree, sigma)
    out: dict[str, Rate] = {}
    for p in (0, 1):
        out[f"p{p}_bluff"] = bluff_rate(tree, sigma, p, weights=w)
        out[f"p{p}_call"] = call_rate(tree, sigma, p, weights=w)
        out[f"p{p}_call_vs_truth"] = call_rate(tree, sigma, p, claim_lie=False, weights=w)
        for certain, name in ((False, "uncertain"), (True, "certain")):
            out[f"p{p}_call_vs_lie_{name}"] = call_rate(
                tree, sigma, p, claim_lie=True, certain=certain, weights=w
            )
    return out


def rates_by(tree: GameTree, sigma: F64, key: npt.NDArray[np.int16], kind: str) -> dict[int, Rate]:
    """Bluff (``kind="bluff"``) or call rate grouped by a per-node feature, e.g. ``node_pile``."""
    fn = bluff_rate if kind == "bluff" else call_rate
    w = node_weights(tree, sigma)
    values = np.unique(key[tree.player >= 0])
    return {int(v): fn(tree, sigma, extra=key == v, weights=w) for v in values}


def draw_probability(tree: GameTree, sigma: F64) -> float:
    """Probability that the game ends at the turn cap with no winner."""
    draws = (tree.player < 0) & (tree.utility == 0.0)
    return float(node_weights(tree, sigma)[draws].sum())
