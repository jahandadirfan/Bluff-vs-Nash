"""Card counting: a particle filter over the cards you can't see (D31).

Each particle is one full guess of where the unseen cards are, consistent with every fact the
tracker holds: your hand, every revealed card, which stacks went to whom, hand sizes.

A claim is evidence too: people mostly claim what they hold. ``PlayModel`` says how a player picks
a claim and its cards from their hand, and each particle is weighted by how likely its hand made
the claim that was entered; a pass is weighed the same way. Its numbers are habits; the friend
profiles (A4) will learn them per friend. ``RANDOM_PLAY`` is the model where a play is a random
draw and claims say nothing.

A play's cards are drawn lazily: ``pools[p, s]`` is seat ``s``'s hand plus its newest play in the
stack, so for the play that can be called, ``pools`` is the hand the player chose from. That play
is drawn (into ``held``) when the same seat plays again or the stack is resolved. Flipped cards
and your pickups reweight particles; if no particle fits, the needed cards are swapped in from
other unknown places (``_repair``). Resampling keeps the particle set healthy.
"""

import math
from dataclasses import dataclass, replace
from functools import cache

import numpy as np
from numpy.typing import NDArray

from bluffnash.advisor.tracker import Call, Input, MyPlay, Pass, TheirPlay, Tracker
from bluffnash.engine import cards as C
from bluffnash.engine.events import RevealEvent, SetAsideEvent
from bluffnash.engine.house import table as T

DEFAULT_PARTICLES = 1000
RESAMPLE_BELOW = 0.5
"""Resample when the effective number of particles falls below this share of them."""
JITTER_SWAPS = 2
"""Card swaps applied to each duplicate particle after resampling, to keep the deals varied."""

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


class BeliefError(RuntimeError):
    """No deal fits the entries: almost always a mistyped entry. Undo and check it."""


@dataclass(frozen=True, slots=True)
class PlayModel:
    stuck_bluff: float = 0.5
    """Chance a player who can't follow honestly bluffs rather than passing or calling."""
    able_bluff: float = 0.15
    """Chance a player who could play honestly bluffs anyway."""
    able_pass: float = 0.1
    """Chance a player who could follow honestly passes instead."""
    call_rate: float = 0.3
    """Chance of calling when a call is allowed, whatever the hand. The filter reads nothing from
    calls; the recommender's rollouts use it to play friends."""


RANDOM_PLAY = PlayModel(stuck_bluff=0.5, able_bluff=1.0, able_pass=0.5)
"""Plays are random draws and neither claims nor passes say anything about a hand."""


@dataclass(frozen=True, slots=True)
class PendingPlay:
    """A seat's newest play in the stack, cards not drawn yet."""

    count: int
    claim: int
    leading: bool


@dataclass(frozen=True, slots=True, eq=False)
class Belief:
    me: int
    models: tuple[PlayModel, ...]
    pools: IntArray
    """(particles, seats, ranks): each seat's hand plus its pending play's cards."""
    held: IntArray
    """(particles, seats, ranks): a seat's other cards in the current stack, drawn."""
    out: IntArray
    """(particles, ranks): unknown cards in stacks that were set aside."""
    weights: FloatArray
    pending: tuple[PendingPlay | None, ...]
    held_sizes: tuple[int, ...]
    floor: IntArray
    """(seats, ranks): cards each seat's pool surely holds (stacks it took with known cards in
    them, less anything it has played since). Jitter and repair never move these."""


# --- start -------------------------------------------------------------------------------------


def new_belief(
    tracker: Tracker,
    rng: np.random.Generator,
    particles: int = DEFAULT_PARTICLES,
    model: PlayModel = PlayModel(),
) -> Belief:
    """Particles for the start of a game: the cards you weren't dealt, shuffled among the others."""
    t = tracker.table
    if t.turn != 0:
        raise ValueError("start the belief at the beginning of the game")
    cfg = t.config
    n, r = cfg.num_players, cfg.num_ranks
    unseen = C.sub((cfg.num_suits,) * r, tracker.hand)
    shuffled = rng.permuted(np.tile(np.repeat(np.arange(r), unseen), (particles, 1)), axis=1)
    pools = np.zeros((particles, n, r), dtype=np.int64)
    start = 0
    for seat in (s for s in range(n) if s != tracker.me):
        size = t.hand_sizes[seat]
        pools[:, seat] = _counts(shuffled[:, start : start + size], r)
        start += size
    return Belief(
        me=tracker.me,
        models=(model,) * n,
        pools=pools,
        held=np.zeros_like(pools),
        out=np.zeros((particles, r), dtype=np.int64),
        weights=np.full(particles, 1.0 / particles),
        pending=(None,) * n,
        held_sizes=(0,) * n,
        floor=np.zeros((n, r), dtype=np.int64),
    )


# --- questions ---------------------------------------------------------------------------------


def unseen_copies(tracker: Tracker, rank: int) -> int:
    """Copies of ``rank`` that could be anywhere but with you: exact card counting."""
    mine = tracker.hand[rank] + tracker.known_out[rank]
    mine += sum(s.cards[rank] for s in tracker.stack if s.cards is not None)
    return tracker.table.config.num_suits - mine


def p_can_be_true(belief: Belief, tracker: Tracker) -> float | None:
    """Chance the player of the latest play held enough of the claimed rank to make it honestly.
    None when there is no such play or it was yours. Exactly 0 only when counting proves it."""
    last = tracker.table.last
    if last is None or last.player == belief.me:
        return None
    if last.count > unseen_copies(tracker, last.claim):
        return 0.0
    able = belief.pools[:, last.player, last.claim] >= last.count
    return max(float(belief.weights[able].sum()), _floor(belief))


def p_lie(belief: Belief, tracker: Tracker) -> float | None:
    """Chance the latest play is a bluff, under the play model. None as for ``p_can_be_true``."""
    last = tracker.table.last
    if last is None or last.player == belief.me:
        return None
    if last.count > unseen_copies(tracker, last.claim):
        return 1.0
    seat = last.player
    play = belief.pending[seat]
    if play is None:
        raise ValueError("the belief is behind the tracker")
    honest = np.zeros(belief.pools.shape[2], dtype=np.int64)
    honest[last.claim] = last.count
    true = _p_cards(belief.pools[:, seat], play, belief.models[seat], honest)
    return min(float(belief.weights @ (1.0 - true)), 1.0 - _floor(belief))


@dataclass(frozen=True, slots=True, eq=False)
class Deals:
    """``k`` full deals drawn from the belief: where every card is, in each."""

    hands: IntArray
    """(k, seats, ranks), your own hand included."""
    pile: IntArray
    """(k, ranks): the current stack."""
    last: IntArray | None
    """(k, ranks): the real cards of the callable play; None when there is none."""
    discard: IntArray
    """(k, ranks): every set-aside card."""


def sample_deals(belief: Belief, tracker: Tracker, k: int, rng: np.random.Generator) -> Deals:
    """Draw ``k`` particles by weight and draw the cards of their plays still pending."""
    weights = belief.weights / belief.weights.sum()
    idx = rng.choice(len(weights), size=k, p=weights)
    sub = replace(
        belief,
        pools=belief.pools[idx],
        held=belief.held[idx],
        out=belief.out[idx],
        weights=np.full(k, 1.0 / k),
    )
    r = belief.pools.shape[2]
    last = tracker.table.last
    last_cards: IntArray | None = None
    if last is not None and last.player != belief.me:
        before = sub.held[:, last.player].copy()
        sub = _draw_pending(sub, rng, seats=(last.player,))
        last_cards = sub.held[:, last.player] - before
    elif last is not None:
        mine = tracker.stack[-1].cards
        assert mine is not None
        last_cards = np.tile(np.array(mine, dtype=np.int64), (k, 1))
    sub = _draw_pending(sub, rng)
    known = np.zeros(r, dtype=np.int64)
    for segment in tracker.stack:
        if segment.cards is not None:
            known += np.array(segment.cards, dtype=np.int64)
    hands = sub.pools.copy()
    hands[:, belief.me] = np.array(tracker.hand, dtype=np.int64)
    return Deals(
        hands=hands,
        pile=sub.held.sum(axis=1) + known,
        last=last_cards,
        discard=sub.out + np.array(tracker.known_out, dtype=np.int64),
    )


def _floor(belief: Belief) -> float:
    """Sampling alone never claims certainty: the smallest chance it reports."""
    return 0.5 / len(belief.weights)


# --- updates -----------------------------------------------------------------------------------


def update(
    belief: Belief, before: Tracker, entry: Input, after: Tracker, rng: np.random.Generator
) -> Belief:
    """The belief after ``entry`` took the tracker from ``before`` to ``after``."""
    new_events = after.table.history[len(before.table.history) :]
    match entry:
        case MyPlay():
            return belief
        case TheirPlay():
            leading = before.table.round_rank is None
            play = PendingPlay(entry.count, entry.claim, leading)
            return _their_play(belief, before.table.current_player, play, rng)
        case Pass():
            seat = before.table.current_player
            if before.table.round_rank is not None and seat != belief.me:
                belief = _passed(belief, before, seat, rng)
            if any(isinstance(e, SetAsideEvent) for e in new_events):
                belief = _draw_pending(belief, rng)
                return _cleared(belief, belief.pools, belief.out + belief.held.sum(axis=1))
            return belief
        case Call():
            reveal = next(e for e in new_events if isinstance(e, RevealEvent))
            return _call(belief, before, entry, reveal, rng)


def _their_play(belief: Belief, seat: int, play: PendingPlay, rng: np.random.Generator) -> Belief:
    belief = _draw_pending(belief, rng, seats=(seat,))
    like, _ = _claim_odds(belief.pools[:, seat], play, belief.models[seat])
    belief = replace(belief, pending=_with(belief.pending, seat, play))
    belief, _ = _reweighted(belief, like, rng)
    return belief


def _passed(belief: Belief, before: Tracker, seat: int, rng: np.random.Generator) -> Belief:
    """A friend passed on following: weight each hand by how likely it was to pass. The model
    picks a size first (any legal one, at random), then plays or passes."""
    rank = before.table.round_rank
    assert rank is not None
    belief = _draw_pending(belief, rng, seats=(seat,))
    model = belief.models[seat]
    sizes = T.play_sizes(before.table)
    if not len(sizes):
        return belief
    hands = belief.pools[:, seat]
    able = hands[:, rank, None] >= np.array(sizes)[None, :]
    like = np.where(able, model.able_pass, 1.0 - model.stuck_bluff).mean(axis=1)
    belief, _ = _reweighted(belief, like, rng)
    return belief


def _call(
    belief: Belief, before: Tracker, entry: Call, reveal: RevealEvent, rng: np.random.Generator
) -> Belief:
    revealed = np.array(reveal.cards, dtype=np.int64)
    claimer = before.stack[-1].player
    if claimer != belief.me:
        belief = _flipped(belief, claimer, revealed, rng)
    if reveal.taker == belief.me:
        pickup = entry.pickup if entry.pickup is not None else C.zeros(len(revealed))
        return _picked_up(belief, np.array(pickup, dtype=np.int64), rng)
    known = revealed.copy()
    for segment in before.stack[:-1]:
        if segment.cards is not None:
            known += np.array(segment.cards, dtype=np.int64)
    belief = _draw_pending(belief, rng)
    pools = belief.pools.copy()
    pools[:, reveal.taker] += belief.held.sum(axis=1) + known
    floor = belief.floor.copy()
    floor[reveal.taker] += known
    return _cleared(replace(belief, floor=floor), pools, belief.out)


def _flipped(belief: Belief, seat: int, revealed: IntArray, rng: np.random.Generator) -> Belief:
    """A friend's play was flipped: weight each hand by how likely it was to produce those cards."""
    play = belief.pending[seat]
    if play is None:
        raise ValueError("the belief is behind the tracker")
    model = belief.models[seat]
    like = _p_cards(belief.pools[:, seat], play, model, revealed)
    if not like.any():
        belief, fixed = _repair(belief, {seat: np.broadcast_to(revealed, belief.out.shape)}, rng)
        like = _p_cards(belief.pools[:, seat], play, model, revealed) * fixed
    belief, _ = _reweighted(belief, like, rng)
    pools = belief.pools.copy()
    pools[:, seat] -= revealed
    return replace(
        belief,
        pools=pools,
        pending=_with(belief.pending, seat, None),
        floor=_lowered(belief.floor, seat, revealed),
    )


def _picked_up(belief: Belief, pickup: IntArray, rng: np.random.Generator) -> Belief:
    """You took the stack and entered its unknown cards. Each particle proposes who gave which (a
    random split of your pickup) and is weighted by that split's chance over the proposal's: an
    unbiased estimate of how well the particle explains the pickup. Within one stack, a friend's
    cards are treated as a random draw from their hand."""
    owed = []
    for seat, (play, held) in enumerate(zip(belief.pending, belief.held_sizes, strict=True)):
        count = (play.count if play else 0) + held
        if count:
            owed.append((seat, count))
    belief = replace(belief, pools=belief.pools + belief.held, held=np.zeros_like(belief.held))
    remaining = np.tile(pickup, (len(belief.weights), 1))
    splits: dict[int, IntArray] = {}
    proposal = np.ones(len(belief.weights))
    for seat, count in owed[:-1]:
        given, rest = _draw(remaining, count, rng)
        proposal *= _hypergeom(remaining, given)
        splits[seat], remaining = given, rest
    if owed:
        splits[owed[-1][0]] = remaining
    like = _split_odds(belief.pools, splits) / proposal
    if not like.any():
        belief, fixed = _repair(belief, splits, rng)
        like = _split_odds(belief.pools, splits) / proposal * fixed
    belief, idx = _reweighted(belief, like, rng)
    pools = belief.pools.copy()
    for seat, given in splits.items():
        pools[:, seat] -= given if idx is None else given[idx]
    floor = belief.floor
    for seat, count in owed:
        floor = _lowered(floor, seat, np.full(floor.shape[1], count))
    return _cleared(replace(belief, floor=floor), pools, belief.out)


def _split_odds(pools: IntArray, splits: dict[int, IntArray]) -> FloatArray:
    odds = np.ones(len(pools))
    for seat, given in splits.items():
        odds *= _hypergeom(pools[:, seat], given)
    return odds


# --- the play model ----------------------------------------------------------------------------


def _claim_odds(
    hands: IntArray, play: PendingPlay, model: PlayModel
) -> tuple[FloatArray, FloatArray]:
    """For each hand: how likely it makes this claim, and the chance that claim is honest.

    Leading: an honest leader names one of the ranks they hold enough of, at random; a bluffing
    leader names any rank. Following: a player who can follow honestly plays (unless they pass,
    ``able_pass``); one who can't bluffs with chance ``stuck_bluff``."""
    k, c = play.count, play.claim
    able = hands[:, c] >= k
    if play.leading:
        options = (hands >= k).sum(axis=1)
        honest = np.where(able, (1.0 - model.able_bluff) / np.maximum(options, 1), 0.0)
        bluff = np.where(options > 0, model.able_bluff, 1.0) / hands.shape[1]
        like = honest + bluff
        return like, honest / like
    like = np.where(able, 1.0 - model.able_pass, model.stuck_bluff)
    return like, np.where(able, 1.0 - model.able_bluff, 0.0)


def _p_cards(hands: IntArray, play: PendingPlay, model: PlayModel, cards: IntArray) -> FloatArray:
    """Chance the play's cards are exactly ``cards``: an honest play is ``count`` of the claim,
    a bluff is a random draw from the hand."""
    _, honest = _claim_odds(hands, play, model)
    honest_set = bool(cards[play.claim] == play.count == int(cards.sum()))
    result: FloatArray = honest * honest_set + (1.0 - honest) * _hypergeom(hands, cards)
    return result


def _draw_play(
    hands: IntArray, play: PendingPlay, model: PlayModel, rng: np.random.Generator
) -> IntArray:
    _, honest = _claim_odds(hands, play, model)
    drawn, _ = _draw(hands, play.count, rng)
    honest_set = np.zeros_like(drawn)
    honest_set[:, play.claim] = play.count
    pick: BoolArray = rng.random(len(hands)) < honest
    cards: IntArray = np.where(pick[:, None], honest_set, drawn)
    return cards


def _draw_pending(
    belief: Belief, rng: np.random.Generator, seats: tuple[int, ...] | None = None
) -> Belief:
    """Draw the cards of the pending plays (of ``seats``, default all) into ``held``."""
    chosen = range(len(belief.pending)) if seats is None else seats
    todo = [s for s in chosen if belief.pending[s] is not None]
    if not todo:
        return belief
    pools, held = belief.pools.copy(), belief.held.copy()
    pending, held_sizes, floor = belief.pending, belief.held_sizes, belief.floor
    for seat in todo:
        play = pending[seat]
        assert play is not None
        cards = _draw_play(pools[:, seat], play, belief.models[seat], rng)
        pools[:, seat] -= cards
        held[:, seat] += cards
        pending = _with(pending, seat, None)
        held_sizes = _with(held_sizes, seat, held_sizes[seat] + play.count)
        floor = _lowered(floor, seat, np.full(floor.shape[1], play.count))
    return replace(
        belief, pools=pools, held=held, pending=pending, held_sizes=held_sizes, floor=floor
    )


def _lowered(floor: IntArray, seat: int, by: IntArray) -> IntArray:
    """The sure cards of ``seat`` after it gave up cards: each rank may have dropped by ``by``."""
    new = floor.copy()
    new[seat] = np.maximum(new[seat] - by, 0)
    return new


# --- helpers -----------------------------------------------------------------------------------


def _with[T](values: tuple[T, ...], index: int, value: T) -> tuple[T, ...]:
    return (*values[:index], value, *values[index + 1 :])


def _counts(ranks: IntArray, num_ranks: int) -> IntArray:
    """(particles, k) rank indices → (particles, ranks) counts."""
    counts: IntArray = (ranks[..., None] == np.arange(num_ranks)).sum(axis=1)
    return counts


def _cleared(belief: Belief, pools: IntArray, out: IntArray) -> Belief:
    n = len(belief.pending)
    return replace(
        belief,
        pools=pools,
        held=np.zeros_like(pools),
        out=out,
        pending=(None,) * n,
        held_sizes=(0,) * n,
    )


def _draw(counts: IntArray, k: int, rng: np.random.Generator) -> tuple[IntArray, IntArray]:
    """Draw ``k`` cards at random from each row's cards: (drawn, rest)."""
    rest = counts.copy()
    drawn = np.zeros_like(rest)
    rows = np.arange(len(rest))
    for _ in range(k):
        cum = rest.cumsum(axis=1)
        pick = (cum > rng.random(len(rest))[:, None] * cum[:, -1:]).argmax(axis=1)
        rest[rows, pick] -= 1
        drawn[rows, pick] += 1
    return drawn, rest


def _hypergeom(hands: IntArray, cards: IntArray) -> FloatArray:
    """Chance a random draw of ``cards.sum()`` cards from each hand is exactly ``cards``.
    ``cards`` is one row for all hands, or one row per hand."""
    rows = np.broadcast_to(cards, hands.shape)
    sizes = hands.sum(axis=1)
    table = _comb_table(int(max(sizes.max(), rows.max())) + 1)
    num = np.prod(table[hands, rows], axis=1)
    result: FloatArray = num / table[sizes, rows.sum(axis=1)]
    return result


@cache
def _comb_table(size: int) -> FloatArray:
    return np.array([[math.comb(n, k) for k in range(size)] for n in range(size)], dtype=float)


def _reweighted(
    belief: Belief, like: FloatArray, rng: np.random.Generator
) -> tuple[Belief, NDArray[np.intp] | None]:
    """Multiply in ``like``, resampling if needed. Also returns the resampling index, if any."""
    weights = belief.weights * like
    total = weights.sum()
    if total <= 0:
        raise BeliefError("no deal fits what was entered; check the last few entries")
    weights = weights / total
    ess = 1.0 / np.square(weights).sum()
    if ess >= RESAMPLE_BELOW * len(weights) and np.all(weights > 0):
        return replace(belief, weights=weights), None
    n = len(weights)
    points = (rng.random() + np.arange(n)) / n
    idx = np.minimum(np.searchsorted(np.cumsum(weights), points, side="right"), n - 1)
    resampled = replace(
        belief,
        pools=belief.pools[idx],
        held=belief.held[idx],
        out=belief.out[idx],
        weights=np.full(n, 1.0 / n),
    )
    duplicate = np.concatenate([[False], idx[1:] == idx[:-1]])
    return _jittered(resampled, duplicate, rng), idx


def _jittered(belief: Belief, rows: BoolArray, rng: np.random.Generator) -> Belief:
    """Swap a few cards between the free places (friends with nothing in the stack, and the
    set-aside cards) in the given particles, keeping every seat's sure cards. Resampling copies
    particles; this keeps the copies from all being the same deal."""
    free = [
        s
        for s in range(len(belief.pending))
        if s != belief.me and belief.pending[s] is None and belief.held_sizes[s] == 0
    ]
    if len(free) + 1 < 2 or not rows.any():
        return belief
    pools, out = belief.pools.copy(), belief.out.copy()
    for p in np.flatnonzero(rows):
        for _ in range(JITTER_SWAPS):
            _swap_free(pools[p], out[p], belief.floor, free, rng)
    return replace(belief, pools=pools, out=out)


def _swap_free(
    pools: IntArray, out: IntArray, floor: IntArray, free: list[int], rng: np.random.Generator
) -> None:
    """One swap inside one particle's own arrays: a card from place A for a different rank from
    place B. A place is a free seat (index) or the set-aside cards (-1)."""
    a, b = rng.choice([*free, -1], size=2, replace=False)
    spare_a = out if a < 0 else pools[a] - floor[a]
    spare_b = out if b < 0 else pools[b] - floor[b]
    ranks_a, ranks_b = np.flatnonzero(spare_a > 0), np.flatnonzero(spare_b > 0)
    if not len(ranks_a) or not len(ranks_b):
        return
    ra, rb = int(rng.choice(ranks_a)), int(rng.choice(ranks_b))
    if ra == rb:
        return
    place_a = out if a < 0 else pools[a]
    place_b = out if b < 0 else pools[b]
    place_a[ra] -= 1
    place_a[rb] += 1
    place_b[rb] -= 1
    place_b[ra] += 1


def _repair(
    belief: Belief, needs: dict[int, IntArray], rng: np.random.Generator
) -> tuple[Belief, BoolArray]:
    """Rare fallback when no particle fits: in each particle, swap the cards each seat in
    ``needs`` must hold in from other unknown places (other hands, cards in the stack, set-aside
    cards), giving back cards it can spare. Every seat keeps its sure cards and its own needs;
    sizes and rank totals are kept. Earlier evidence may fit a little less well. Also returns
    which particles could be repaired; the rest are left as they were."""
    pools, held, out = belief.pools.copy(), belief.held.copy(), belief.out.copy()
    fixed = np.ones(len(pools), dtype=bool)
    for p in range(len(pools)):
        trial = (pools[p].copy(), held[p].copy(), out[p].copy())
        try:
            _repair_one(belief, needs, p, *trial, rng)
        except BeliefError:
            fixed[p] = False
            continue
        pools[p], held[p], out[p] = trial
    if not fixed.any():
        raise BeliefError("no deal fits what was entered; check the last few entries")
    return replace(belief, pools=pools, held=held, out=out), fixed


def _repair_one(
    belief: Belief,
    needs: dict[int, IntArray],
    p: int,
    pools: IntArray,
    held: IntArray,
    out: IntArray,
    rng: np.random.Generator,
) -> None:
    """Repair particle ``p`` in place, in its own copied (seats, ranks) arrays."""
    n, r = pools.shape
    zero = np.zeros(r, dtype=np.int64)
    keep = [np.maximum(belief.floor[s], needs[s][p] if s in needs else zero) for s in range(n)]
    places = [(pools[s], keep[s]) for s in range(n) if s != belief.me]
    places += [(held[s], zero) for s in range(n) if s != belief.me] + [(out, zero)]
    for seat, need in needs.items():
        for rank in range(r):
            while pools[seat, rank] < need[p, rank]:
                _swap_in(pools[seat], rank, keep[seat], places, rng)


def _swap_in(
    hand: IntArray,
    rank: int,
    keep: IntArray,
    places: list[tuple[IntArray, IntArray]],
    rng: np.random.Generator,
) -> None:
    """One swap inside one particle's own arrays: ``hand`` gains a ``rank`` card from a place
    that can spare one and gives back a card above its own ``keep``."""
    donors = [place for place, floor in places if place is not hand and place[rank] > floor[rank]]
    spare = [x for x in range(len(keep)) if x != rank and hand[x] > keep[x]]
    if not spare or not donors:
        raise BeliefError("no deal fits what was entered; check the last few entries")
    give = spare[int(rng.integers(len(spare)))]
    donor = donors[int(rng.integers(len(donors)))]
    hand[rank] += 1
    hand[give] -= 1
    donor[rank] -= 1
    donor[give] += 1


# --- checks ------------------------------------------------------------------------------------


def check_belief(belief: Belief, tracker: Tracker) -> None:
    """Every particle agrees with every fact the tracker holds. Raises ``AssertionError``."""
    t = tracker.table
    me = belief.me
    _require(bool(np.isclose(belief.weights.sum(), 1.0)), "weights don't sum to 1")
    _require(bool(np.all(belief.weights >= 0)), "negative weight")
    for name in ("pools", "held", "out"):
        _require(bool(np.all(getattr(belief, name) >= 0)), f"negative {name}")
    _require(not belief.pools[:, me].any(), "your seat has hidden cards")
    _require(not belief.held[:, me].any(), "your seat has hidden cards in the stack")
    for seat in (s for s in range(t.config.num_players) if s != me):
        play = belief.pending[seat]
        size = t.hand_sizes[seat] + (play.count if play else 0)
        _require(bool(np.all(belief.pools[:, seat].sum(axis=1) == size)), f"seat {seat} size")
        held = belief.held[:, seat].sum(axis=1)
        _require(bool(np.all(held == belief.held_sizes[seat])), f"seat {seat} stack size")
    unknown = sum(s.count for s in tracker.stack if s.cards is None)
    pending = sum(p.count for p in belief.pending if p)
    _require(unknown == pending + sum(belief.held_sizes), "stack size")
    mine = np.array(C.add(tracker.hand, tracker.known_out), dtype=np.int64)
    for segment in tracker.stack:
        if segment.cards is not None:
            mine += np.array(segment.cards, dtype=np.int64)
    totals = belief.pools.sum(axis=1) + belief.held.sum(axis=1) + belief.out + mine
    _require(bool(np.all(totals == t.config.num_suits)), "a particle has the wrong rank totals")
    _require(
        bool(np.all(belief.pools >= belief.floor)), "a particle moved a card a seat surely holds"
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)
