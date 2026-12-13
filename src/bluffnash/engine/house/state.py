"""House-rules game state and transitions (D26).

Turn flow. Seats are numbered in turn order; finished players are skipped.
  Leading   (no stack): the leader names any rank and plays ``lead_min..lead_max`` cards. A player
            holding fewer than ``lead_min`` passes and the lead moves on, unless nobody can lead,
            in which case a short lead is allowed (otherwise the game could never end).
  Following (a stack):  call bluff on the most recent play, add ``add_min..add_max`` cards claiming
            the round's rank, or pass. Passing keeps that play callable for the next player.
  A call:   the most recent play is revealed. Bluff: its player takes the whole stack; true: the
            caller does. The winner of the call leads a new round.
  All pass: when the turn comes back to the last player who played, they may add or pass (not
            call). If they pass, the stack is set aside out of play and the next player leads.
  Finishing: a play that empties a hand stays callable. It counts once someone adds on top, the
            round ends by passes, or a call shows it was true. Play goes on for places until one
            player is left.

Every step is one explicit action by ``current_player``; nothing happens automatically, so the game
stays a clean extensive-form game for the blueprint solver.
"""

from dataclasses import dataclass, replace

import numpy as np

from bluffnash.engine import cards as C
from bluffnash.engine.actions import PASS, Action, Challenge, Pass, Play
from bluffnash.engine.events import (
    ChallengeEvent,
    PassEvent,
    PlayEvent,
    RevealEvent,
    SetAsideEvent,
)
from bluffnash.engine.house.events import FinishEvent, HouseEvent
from bluffnash.engine.house.rules import HouseRules
from bluffnash.engine.state import HandChange, IllegalActionError

__all__ = [
    "HouseState",
    "IllegalActionError",
    "LastPlay",
    "apply",
    "deal",
    "is_legal",
    "legal_actions",
    "new_game",
    "new_random_game",
    "place_scores",
]


@dataclass(frozen=True, slots=True)
class LastPlay:
    """The most recent play of the round: the only one that can be called."""

    player: int
    play: Play


def place_scores(num_players: int) -> tuple[float, ...]:
    """Score for 1st, 2nd, ... place: evenly spaced from +1 to -1, summing to zero."""
    n = num_players
    return tuple((n + 1 - 2 * k) / (n - 1) for k in range(1, n + 1))


@dataclass(frozen=True, slots=True)
class HouseState:
    config: HouseRules
    hands: tuple[C.Counts, ...]
    pile: C.Counts
    discard: C.Counts
    """Stacks set aside after everyone passed: out of play for the rest of the game."""
    current_player: int
    round_rank: int | None
    """The rank every play this round claims; None while the leader chooses."""
    last: LastPlay | None
    finished: tuple[int, ...]
    """Players whose finish is confirmed, in finishing order."""
    turn: int
    """Decisions taken so far."""
    history: tuple[HouseEvent, ...]
    hand_log: tuple[tuple[HandChange, ...], ...]
    """Per player, private: their hand after each change, keyed by public events so far."""

    def __deepcopy__(self, memo: dict[int, object]) -> "HouseState":
        return self  # immutable

    @property
    def is_terminal(self) -> bool:
        return (
            len(self.finished) >= self.config.num_players - 1 or self.turn >= self.config.max_turns
        )

    @property
    def hand_sizes(self) -> tuple[int, ...]:
        return tuple(C.total(hand) for hand in self.hands)

    @property
    def in_play(self) -> tuple[int, ...]:
        """Seats not yet finished, in seat order."""
        return tuple(p for p in range(self.config.num_players) if p not in self.finished)

    def places(self) -> tuple[float, ...]:
        """Each seat's place (1 = first). Finishers by finishing order; anyone still in (only at the
        turn cap, or the last player) by cards left, fewest first. Ties share the average place."""
        place = [0.0] * self.config.num_players
        for k, p in enumerate(self.finished, start=1):
            place[p] = float(k)
        remaining = sorted(self.in_play, key=lambda p: self.hand_sizes[p])
        start = len(self.finished) + 1
        for i, p in enumerate(remaining):
            tied = [k for k, q in enumerate(remaining) if self.hand_sizes[q] == self.hand_sizes[p]]
            place[p] = start + i if len(tied) == 1 else start + sum(tied) / len(tied)
        return tuple(place)

    def returns(self) -> tuple[float, ...]:
        """Zero-sum place scores at the end; zeros before. Linear in place, so ties average."""
        n = self.config.num_players
        if not self.is_terminal:
            return (0.0,) * n
        return tuple((n + 1 - 2 * k) / (n - 1) for k in self.places())


# --- setup -------------------------------------------------------------------------------------


def deal(config: HouseRules, rng: np.random.Generator, first_player: int) -> tuple[C.Counts, ...]:
    """Shuffle and deal every card one at a time, starting with the seat after the starter, so the
    seats after the starter get any extra cards."""
    n = config.num_players
    deck = np.repeat(np.arange(config.num_ranks), config.num_suits)
    rng.shuffle(deck)
    seats: list[list[int]] = [[] for _ in range(n)]
    for i, rank in enumerate(deck.tolist()):
        seats[(first_player + 1 + i) % n].append(rank)
    return tuple(C.from_ranks(ranks, config.num_ranks) for ranks in seats)


def new_game(
    config: HouseRules,
    hands: tuple[C.Counts, ...],
    first_player: int = 0,
    discard: C.Counts | None = None,
) -> HouseState:
    """Start from an explicit deal. ``discard`` (default none) puts cards out of play, for tests
    and endgame studies."""
    n, r = config.num_players, config.num_ranks
    out = C.zeros(r) if discard is None else discard
    if len(hands) != n or any(len(hand) != r for hand in (*hands, out)):
        raise ValueError(f"deal must have {n} hands, each with {r} ranks")
    per_rank = C.add(out, tuple(sum(col) for col in zip(*hands, strict=True)))
    if any(count != config.num_suits for count in per_rank):
        raise ValueError(f"each rank must appear exactly {config.num_suits} times, got {per_rank}")
    if any(C.total(hand) == 0 for hand in hands):
        raise ValueError("every player must start with cards")
    if not 0 <= first_player < n:
        raise ValueError(f"first_player must be in [0, {n})")
    return HouseState(
        config=config,
        hands=tuple(hands),
        pile=C.zeros(r),
        discard=out,
        current_player=first_player,
        round_rank=None,
        last=None,
        finished=(),
        turn=0,
        history=(),
        hand_log=tuple(((0, hand),) for hand in hands),
    )


def new_random_game(config: HouseRules, rng: np.random.Generator) -> HouseState:
    """A random starter, then a random deal."""
    first = int(rng.integers(config.num_players))
    return new_game(config, deal(config, rng, first), first)


# --- legal actions -----------------------------------------------------------------------------


def _lead_sizes(state: HouseState) -> range:
    cfg = state.config
    held = C.total(state.hands[state.current_player])
    if held >= cfg.lead_min:
        return range(cfg.lead_min, min(cfg.lead_max, held) + 1)
    someone_can_lead = any(state.hand_sizes[p] >= cfg.lead_min for p in state.in_play)
    return range(0) if someone_can_lead else range(1, held + 1)


def _add_sizes(state: HouseState) -> range:
    cfg = state.config
    held = C.total(state.hands[state.current_player])
    return range(cfg.add_min, min(cfg.add_max, held) + 1)


def _can_call(state: HouseState) -> bool:
    return state.last is not None and state.last.player != state.current_player


def legal_actions(state: HouseState) -> list[Action]:
    """All legal actions for ``state.current_player``, in a fixed deterministic order."""
    if state.is_terminal:
        return []
    hand = state.hands[state.current_player]
    if state.round_rank is None:
        sizes = _lead_sizes(state)
        leads: list[Action] = [
            Play(cards, claim)
            for claim in range(state.config.num_ranks)
            for size in sizes
            for cards in C.sub_multisets(hand, size)
        ]
        return leads or [PASS]
    actions: list[Action] = [Challenge()] if _can_call(state) else []
    actions += [
        Play(cards, state.round_rank)
        for size in _add_sizes(state)
        for cards in C.sub_multisets(hand, size)
    ]
    actions.append(PASS)
    return actions


def is_legal(state: HouseState, action: Action) -> bool:
    """Same answer as ``action in legal_actions(state)``, without listing every action."""
    if state.is_terminal:
        return False
    leading = state.round_rank is None
    if isinstance(action, Challenge):
        return not leading and _can_call(state)
    if isinstance(action, Pass):
        return not leading or len(_lead_sizes(state)) == 0
    if not isinstance(action, Play):
        return False
    hand = state.hands[state.current_player]
    sizes = _lead_sizes(state) if leading else _add_sizes(state)
    return (
        len(action.cards) == state.config.num_ranks
        and all(c >= 0 for c in action.cards)
        and (
            0 <= action.claim < state.config.num_ranks
            if leading
            else action.claim == state.round_rank
        )
        and action.size in sizes
        and C.contains(hand, action.cards)
    )


# --- transitions -------------------------------------------------------------------------------


def apply(state: HouseState, action: Action) -> HouseState:
    """Return the state after ``action``. Raises ``IllegalActionError`` for an illegal action."""
    if not is_legal(state, action):
        raise IllegalActionError(f"{action} is not legal for player {state.current_player}")
    if isinstance(action, Play):
        new = _apply_play(state, action)
    elif isinstance(action, Challenge):
        new = _apply_call(state)
    else:
        new = _apply_pass(state)
    return _log_hand_changes(state, replace(new, turn=state.turn + 1))


def _log_hand_changes(before: HouseState, after: HouseState) -> HouseState:
    if after.hands == before.hands:
        return after
    seen = len(after.history)
    log = tuple(
        entries if new == old else (*entries, (seen, new))
        for entries, old, new in zip(after.hand_log, before.hands, after.hands, strict=True)
    )
    return replace(after, hand_log=log)


def _next_in_play(state: HouseState, player: int) -> int:
    """The next unfinished seat after ``player`` in turn order."""
    n = state.config.num_players
    for step in range(1, n + 1):
        seat = (player + step) % n
        if seat not in state.finished:
            return seat
    raise AssertionError("no player left in play")


def _finish(state: HouseState, player: int) -> HouseState:
    finished = (*state.finished, player)
    return replace(
        state,
        finished=finished,
        history=(*state.history, FinishEvent(player, len(finished))),
    )


def _new_round(state: HouseState, leader: int) -> HouseState:
    return replace(state, current_player=leader, round_rank=None, last=None)


def _with_hand(hands: tuple[C.Counts, ...], player: int, hand: C.Counts) -> tuple[C.Counts, ...]:
    return (*hands[:player], hand, *hands[player + 1 :])


def _apply_play(state: HouseState, play: Play) -> HouseState:
    p = state.current_player
    new = state
    prev = state.last
    if prev is not None and prev.player != p and C.total(state.hands[prev.player]) == 0:
        new = _finish(new, prev.player)  # their last play is covered: it can't be called now
    new = replace(
        new,
        hands=_with_hand(new.hands, p, C.sub(new.hands[p], play.cards)),
        pile=C.add(new.pile, play.cards),
        round_rank=play.claim,
        last=LastPlay(p, play),
        history=(*new.history, PlayEvent(p, play.size, play.claim)),
    )
    return replace(new, current_player=_next_in_play(new, p))


def _apply_call(state: HouseState) -> HouseState:
    last = state.last
    assert last is not None
    caller, claimer = state.current_player, last.player
    lie = last.play.is_lie
    taker = claimer if lie else caller
    new = replace(
        state,
        hands=_with_hand(state.hands, taker, C.add(state.hands[taker], state.pile)),
        pile=C.zeros(state.config.num_ranks),
        history=(
            *state.history,
            ChallengeEvent(caller),
            RevealEvent(claimer, caller, last.play.cards, lie, taker),
        ),
    )
    if not lie and C.total(state.hands[claimer]) == 0:
        new = _finish(new, claimer)
    winner = caller if lie else claimer
    leader = winner if winner not in new.finished else _next_in_play(new, winner)
    return _new_round(new, leader)


def _set_aside(state: HouseState, after: int) -> HouseState:
    """Everyone passed: the stack leaves play and the next player after ``after`` leads."""
    leader = _next_in_play(state, after)
    new = replace(
        state,
        discard=C.add(state.discard, state.pile),
        pile=C.zeros(state.config.num_ranks),
        history=(*state.history, SetAsideEvent(C.total(state.pile), leader)),
    )
    return _new_round(new, leader)


def _apply_pass(state: HouseState) -> HouseState:
    p = state.current_player
    new = replace(state, history=(*state.history, PassEvent(p)))
    last = state.last
    if last is None:  # a leader who can't lead
        return replace(new, current_player=_next_in_play(new, p))
    if last.player == p:  # the last player declined their extra chance
        return _set_aside(new, p)
    nxt = _next_in_play(new, p)
    if nxt != last.player:
        return replace(new, current_player=nxt)
    if C.total(new.hands[nxt]) > 0:
        return replace(new, current_player=nxt)  # extra chance: add more or pass
    new = _finish(new, nxt)  # everyone passed on their last cards
    return new if new.is_terminal else _set_aside(new, nxt)
