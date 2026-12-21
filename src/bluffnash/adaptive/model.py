"""The opponent model: a few offsets from the equilibrium, fitted to what was seen.

**Parameters.** Per opponent seat, one offset per bucket:
- *lies*, 4 buckets: pile empty or not x the claimer holds 2 or fewer cards or more;
- *calls* (when the exploiter claims), 3 buckets: 1, 2, or 3+ cards in the pile.

The model's strategy is the equilibrium *mixed with a habit*. With offset d and u = tanh(d), at
every information set in the bucket the opponent plays like the equilibrium, except that a share
|u| of the time it follows a fixed habit: always lie (call) for u > 0, never for u < 0. So the
probability p of lying (calling) becomes p + (1 - p) u, or p (1 + u). Forced lies stay forced, and
within "lie" or "honest" the equilibrium's choice of cards is kept. Offset 0 is CFR itself, so a
new opponent is assumed to play the equilibrium and there is nothing to exploit yet. The game has
about 120k information sets per seat; seven numbers per seat can be learned from a few hundred
games. (A log-odds shift was tried first, D37: it cannot turn "the equilibrium never calls here"
into "always calls", so it could not represent an always-caller.)

**What it learns from** (``observe_game``): only the exploiter's own view. Its opponent's calls
are always seen. A claim's truth is seen only when the exploiter called it (the cards are flipped
for both players), so declined claims teach nothing.

**Why revealed claims are not a biased sample.** The exploiter calls more where it suspects lies,
so the claims it sees flipped are lie-heavy. But it decides with only its own information: *given
its information set*, calling is independent of whether the claim is true. So each observation is
scored by the probability of its outcome given the exploiter's information set at the time,
computed exactly on the game tree. The histories in that set are every hidden hand consistent with
what it saw, weighted by chance and by the opponent's reach under the current model. No reweighting
is needed. (An earlier version reweighted by 1 / call probability with a cap, and the cap biased the
estimated lie rates upward: D37.)

**Fit.** Per bucket, the offset maximises the decayed log-likelihood of its observations plus a
normal prior centred on 0 (``prior_scale``), by a grid search refined once. Each observation's
weight decays by ``decay`` per game, so a player who changes style is tracked.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal, Self

import numpy as np
import numpy.typing as npt

from bluffnash.adaptive.features import InfosetFeatures
from bluffnash.engine.actions import Action, Challenge
from bluffnash.engine.labels import DecisionRecord
from bluffnash.engine.state import Phase
from bluffnash.solvers.analysis import node_weights
from bluffnash.solvers.best_response import reaches
from bluffnash.solvers.tree import F64, GameTree
from bluffnash.spiel.minibluff import ActionCodec

LIE_BUCKETS = 4
CALL_BUCKETS = 3
MAX_OFFSET = 8.0
COARSE_STEP = 0.2
FINE_STEP = 0.01

Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

LIE_LABELS = ("empty pile, <=2 cards", "empty pile, 3+ cards", "on a pile, <=2 cards",
              "on a pile, 3+ cards")  # fmt: skip
CALL_LABELS = ("pile of 1", "pile of 2", "pile of 3+")


def lie_bucket(pile: npt.ArrayLike, own_cards: npt.ArrayLike) -> Ints:
    """Bucket of a claim: 2 x (the pile already has cards) + (the claimer holds 3 or more)."""
    on_pile = (np.asarray(pile) > 0).astype(np.int64)
    return np.asarray(2 * on_pile + (np.asarray(own_cards) >= 3), dtype=np.int64)


def call_bucket(pile: npt.ArrayLike) -> Ints:
    """Bucket of a call decision: 0, 1, 2 for 1, 2, 3+ cards in the pile (claim included)."""
    return np.asarray(np.clip(np.asarray(pile, dtype=np.int64), 1, 3) - 1, dtype=np.int64)


@dataclass(frozen=True)
class Sighting:
    """One thing the exploiter saw the opponent do, tied to the exploiter's own information."""

    kind: Literal["lie", "call"]
    seat: int
    """The opponent's seat."""
    key: str
    """The exploiter's information state: at its call decision ("lie": it called the claim), or at
    its own claim ("call": the opponent then called it or let it stand)."""
    action: Action | None
    """"call" only: the exploiter's claim that the opponent answered."""
    outcome: bool
    """The claim was a lie / the opponent called."""


def observe_game(
    records: Sequence[DecisionRecord], my_seat: int, my_moves: Sequence[tuple[str, Action]]
) -> list[Sighting]:
    """What ``my_seat`` learned about its opponent in one game.

    ``my_moves`` is the exploiter's (information state, move) at each of its decisions, in order.
    A claim's truth is read only where the exploiter called it: the cards were then shown.
    """
    moves = iter(my_moves)
    seen: list[Sighting] = []
    last_claim: tuple[str, Action] | None = None
    for rec in records:
        if rec.player == my_seat:
            key, action = next(moves)
            if action != rec.action:
                raise ValueError("the exploiter's moves and the game record are out of step")
            if rec.phase is Phase.PLAY:
                last_claim = (key, action)
            elif isinstance(action, Challenge):
                seen.append(Sighting("lie", 1 - my_seat, key, None, bool(rec.claim_was_lie)))
        elif rec.phase is Phase.CHALLENGE:
            if last_claim is None:
                raise ValueError("an opponent call decision with no claim before it")
            called = isinstance(rec.action, Challenge)
            seen.append(Sighting("call", 1 - my_seat, last_claim[0], last_claim[1], called))
    if next(moves, None) is not None:
        raise ValueError("more exploiter moves than exploiter decisions")
    return seen


@dataclass(frozen=True)
class ModelSettings:
    prior_scale: float = 0.5
    """Standard deviation of the normal prior on each offset."""
    decay: float = 0.99
    min_weight: float = 1e-3
    """Sightings whose decayed weight falls below this are dropped."""


@dataclass(frozen=True)
class OpponentModel:
    """Everything seen so far, each sighting stamped with its game number."""

    settings: ModelSettings
    sightings: tuple[tuple[int, Sighting], ...] = ()
    games: int = 0

    def updated(self, sightings: Sequence[Sighting]) -> Self:
        """The model after one more game."""
        horizon = np.log(self.settings.min_weight) / np.log(self.settings.decay)
        kept = tuple((g, s) for g, s in self.sightings if self.games - g < horizon)
        new = tuple((self.games, s) for s in sightings)
        return replace(self, sightings=kept + new, games=self.games + 1)

    def weight(self, game: int) -> float:
        return float(self.settings.decay ** (self.games - 1 - game))

    def evidence(self, seat: int) -> float:
        """Decayed number of sightings of the opponent in ``seat``."""
        return sum(self.weight(g) for g, s in self.sightings if s.seat == seat)


@dataclass(frozen=True)
class Offsets:
    lie: F64
    """(seat, bucket)"""
    call: F64

    @classmethod
    def zero(cls) -> "Offsets":
        return cls(np.zeros((2, LIE_BUCKETS)), np.zeros((2, CALL_BUCKETS)))


class ModelFitter:
    """Fits offsets to sightings and turns offsets into a full strategy, on one game tree."""

    def __init__(self, tree: GameTree, nash: F64, feats: InfosetFeatures) -> None:
        self.tree, self.nash = tree, nash
        seat = tree.infoset_player.astype(np.int64)
        lie_b = seat * LIE_BUCKETS + lie_bucket(feats.pile, feats.own_cards)
        lie_cell = np.where(~feats.challenge, lie_b, -1)
        call_cell = np.where(feats.challenge, seat * CALL_BUCKETS + call_bucket(feats.pile), -1)
        self._groups = {
            "lie": _Group.build(tree, nash, tree.pair_is_lie, lie_cell, LIE_BUCKETS),
            "call": _Group.build(tree, nash, tree.pair_is_challenge, call_cell, CALL_BUCKETS),
        }
        self._index = {k: i for i, k in enumerate(tree.infoset_keys)}
        self._codec = ActionCodec(tree.config)
        decisions = np.nonzero(tree.player >= 0)[0]
        order = np.argsort(tree.infoset[decisions], kind="stable")
        self._nodes_sorted = decisions[order]
        self._node_starts = np.searchsorted(
            tree.infoset[self._nodes_sorted], np.arange(tree.num_infosets + 1)
        )
        child = np.nonzero(tree.parent >= 0)[0]
        edge = tree.parent[child].astype(np.int64) * tree.num_pairs + tree.pair[child]
        edge_order = np.argsort(edge)
        self._edge_keys, self._edge_child = edge[edge_order], child[edge_order]
        w = node_weights(tree, nash)
        dec = tree.player >= 0
        self._reach_weight = np.bincount(tree.infoset[dec], w[dec], minlength=tree.num_infosets)

    # -- strategies --

    def policy(self, offsets: Offsets) -> F64:
        """The equilibrium tilted by ``offsets``."""
        sigma = self.nash.copy()
        for name, off in (("lie", offsets.lie), ("call", offsets.call)):
            g = self._groups[name]
            pairs = g.cell >= 0
            sigma[pairs] = g.prob(off.reshape(-1)[g.cell[pairs]], pairs)
        return sigma

    def rates(self, sigma: F64, kind: Literal["lie", "call"]) -> F64:
        """``sigma``'s lie (or call) rate per (seat, bucket), each information set weighted by how
        often equilibrium play reaches it (for reporting)."""
        g = self._groups[kind]
        t = self.tree
        p = np.bincount(t.pair_infoset, sigma * g.mask, minlength=t.num_infosets)
        cell = g.infoset_cell
        has = cell >= 0
        size = g.cells
        w = np.bincount(cell[has], self._reach_weight[has], minlength=size)
        hit = np.bincount(cell[has], (self._reach_weight * p)[has], minlength=size)
        rates: F64 = np.where(w > 0, hit / np.where(w > 0, w, 1.0), np.nan)
        return rates.reshape(2, -1)

    # -- fitting --

    def fit(self, model: OpponentModel, reference: F64) -> Offsets:
        """Offsets that best explain ``model``'s sightings. ``reference`` (the current model of the
        opponent) weights the hidden histories behind each sighting by the opponent's reach."""
        opp_reach = reaches(self.tree, reference)
        fitted = {}
        for kind, shape in (("lie", (2, LIE_BUCKETS)), ("call", (2, CALL_BUCKETS))):
            flat = np.zeros(shape[0] * shape[1])
            obs = [(model.weight(g), s) for g, s in model.sightings if s.kind == kind]
            if obs:
                batch = _Batch.build(self, kind, obs, opp_reach)
                for cell in np.unique(batch.cell_of_obs):
                    flat[cell] = batch.best_offset(int(cell), model.settings.prior_scale)
            fitted[kind] = flat.reshape(shape)
        return Offsets(fitted["lie"], fitted["call"])

    def _nodes(self, infoset: int) -> Ints:
        lo, hi = self._node_starts[infoset], self._node_starts[infoset + 1]
        nodes: Ints = self._nodes_sorted[lo:hi]
        return nodes

    def _pair(self, infoset: int, action: Action) -> int:
        lo = int(self.tree.infoset_first_pair[infoset])
        hi = lo + int(self.tree.infoset_num_actions[infoset])
        match = np.nonzero(self.tree.pair_action[lo:hi] == self._codec.encode(action))[0]
        if len(match) != 1:
            raise ValueError(f"{action} is not a legal move at {self.tree.infoset_keys[infoset]!r}")
        return lo + int(match[0])

    def _children(self, nodes: Ints, pair: int) -> Ints:
        keys = nodes.astype(np.int64) * self.tree.num_pairs + pair
        at = np.searchsorted(self._edge_keys, keys)
        if not np.array_equal(self._edge_keys[np.minimum(at, len(self._edge_keys) - 1)], keys):
            raise AssertionError("a history has no child for the exploiter's move")
        children: Ints = self._edge_child[at]
        return children


@dataclass(frozen=True, eq=False)
class _Group:
    """One kind of tilt (lie or call): what it moves and by how much, per pair."""

    mask: Bools
    """Pairs in the group (lies, or calls)."""
    cell: Ints
    """Per pair: seat x buckets + bucket, -1 where the tilt does not apply."""
    infoset_cell: Ints
    cells: int
    p: F64
    """Per pair: its information set's group probability under the equilibrium."""
    share: F64
    """Per pair: its share of its side (in the group, or not) under the equilibrium."""
    free: Bools
    """Per pair: its information set has moves on both sides, so the tilt can move it."""
    nash: F64

    @classmethod
    def build(
        cls, tree: GameTree, nash: F64, mask: Bools, infoset_cell: Ints, buckets: int
    ) -> "_Group":
        i = tree.pair_infoset
        p = np.bincount(i, nash * mask, minlength=tree.num_infosets)
        n_in = np.bincount(i, mask.astype(float), minlength=tree.num_infosets)
        n_out = tree.infoset_num_actions - n_in
        free_set = (infoset_cell >= 0) & (n_in > 0) & (n_out > 0)
        side_p = np.where(mask, p[i], 1.0 - p[i])
        side_n = np.where(mask, n_in[i], n_out[i])
        safe = np.where(side_p > 0, side_p, 1.0)
        share = np.where(side_p > 0, nash / safe, 1.0 / np.maximum(side_n, 1))
        cell = np.where(infoset_cell[i] >= 0, infoset_cell[i], -1)
        return cls(mask, cell, infoset_cell, 2 * buckets, p[i], share, free_set[i], nash)

    def prob(self, offset: F64, pairs: Bools | Ints) -> F64:
        """Tilted probability of ``pairs`` (a mask or indices) given each one's offset."""
        u, p = np.tanh(offset), self.p[pairs]
        q = np.where(u >= 0.0, p + (1.0 - p) * u, p * (1.0 + u))
        tilted = np.where(self.mask[pairs], q, 1.0 - q) * self.share[pairs]
        out: F64 = np.where(self.free[pairs], tilted, self.nash[pairs])
        return out


@dataclass(frozen=True, eq=False)
class _Batch:
    """The sightings of one kind, flattened: one row per (sighting, hidden history behind it).

    - "lie": the rows are the histories in the exploiter's call-decision information set; each
      row's pair is the opponent claim that led there. P(outcome) = sum of w x P(claim) over rows
      whose claim matches the outcome, divided by the sum over all rows.
    - "call": the rows are the histories in the exploiter's claim information set; each row's pair
      is the opponent's call at the history the claim leads to. P(call) = sum of w x P(call) / sum
      of w.

    ``w`` is chance x the opponent's reach before that pair: the exploiter's own reach is the same
    for every history in its information set, so it cancels.
    """

    kind: str
    group: _Group
    obs: Ints
    pair: Ints
    weight: F64
    match: Bools
    """"lie" rows: the claim agrees with the outcome."""
    outcome: Bools
    """Per sighting: what was seen."""
    obs_weight: F64
    cell_of_obs: Ints

    @classmethod
    def build(cls, fitter: ModelFitter, kind: str, sightings: Sequence[tuple[float, Sighting]],
              reach: tuple[F64, F64]) -> "_Batch":  # fmt: skip
        group = fitter._groups[kind]
        rows = [cls._rows(fitter, kind, s, reach) for _, s in sightings]
        cells = np.empty(len(rows), dtype=np.int64)
        for k, (pairs, _, _) in enumerate(rows):
            cell = np.unique(group.cell[pairs])
            if len(cell) != 1 or cell[0] < 0:
                raise AssertionError(f"a sighting spans buckets {cell}: buckets must be public")
            cells[k] = cell[0]
        obs = np.concatenate([np.full(len(r[0]), k) for k, r in enumerate(rows)])
        pair, weight, match = (np.concatenate(c) for c in zip(*rows, strict=True))
        outcome = np.array([s.outcome for _, s in sightings])
        obs_weight = np.array([w for w, _ in sightings])
        return cls(kind, group, obs, pair, weight, match, outcome, obs_weight, cells)

    @staticmethod
    def _rows(fitter: ModelFitter, kind: str, s: Sighting,
              reach: tuple[F64, F64]) -> tuple[Ints, F64, Bools]:  # fmt: skip
        t = fitter.tree
        infoset = fitter._index[s.key]
        opp = 1 - int(t.infoset_player[infoset])
        nodes = fitter._nodes(infoset)
        if kind == "lie":
            pairs = t.pair[nodes].astype(np.int64)
            before = t.parent[nodes]
            return pairs, t.chance[before] * reach[opp][before], t.pair_is_lie[pairs] == s.outcome
        if s.action is None:
            raise ValueError("a call sighting needs the exploiter's claim")
        children = fitter._children(nodes, fitter._pair(infoset, s.action))
        if (t.node_phase[children] != 1).any():
            raise AssertionError("the opponent's answer must be a call decision")
        sets = t.infoset[children]
        first, count = t.infoset_first_pair[sets], t.infoset_num_actions[sets]
        pairs = np.array([f + int(np.argmax(t.pair_is_challenge[f : f + c]))
                          for f, c in zip(first, count, strict=True)], dtype=np.int64)  # fmt: skip
        return pairs, t.chance[nodes] * reach[opp][nodes], np.ones(len(nodes), dtype=bool)

    def best_offset(self, cell: int, prior_scale: float) -> float:
        """Maximum a posteriori offset for ``cell``: a coarse grid, then a fine one around it."""
        rows = self.cell_of_obs[self.obs] == cell
        coarse = np.arange(-MAX_OFFSET, MAX_OFFSET + 1e-9, COARSE_STEP)
        best = coarse[int(np.argmax(self._objective(coarse, rows, prior_scale)))]
        fine = np.arange(best - COARSE_STEP, best + COARSE_STEP + 1e-9, FINE_STEP)
        return float(fine[int(np.argmax(self._objective(fine, rows, prior_scale)))])

    def _objective(self, grid: F64, rows: Bools, prior_scale: float) -> F64:
        obs, pair, w = self.obs[rows], self.pair[rows], self.weight[rows]
        n = len(self.obs_weight)
        den_fixed = np.bincount(obs, w, minlength=n)
        values = np.empty(len(grid))
        for j, offset in enumerate(grid):
            prob = self.group.prob(np.full(len(pair), offset), pair)
            if self.kind == "lie":
                num = np.bincount(obs, w * prob * self.match[rows], minlength=n)
                den = np.bincount(obs, w * prob, minlength=n)
            else:
                p_call = np.bincount(obs, w * prob, minlength=n) / np.maximum(den_fixed, 1e-300)
                num, den = np.where(self.outcome, p_call, 1.0 - p_call), np.ones(n)
            used = (den > 0) & (den_fixed > 0)
            like = np.clip(num[used] / den[used], 1e-12, 1.0)
            prior = offset**2 / (2 * prior_scale**2)
            values[j] = float((self.obs_weight[used] * np.log(like)).sum()) - prior
        return values
