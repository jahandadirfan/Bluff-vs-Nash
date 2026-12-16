"""House-rules game state: the public table (``table.py``) plus where every card is (D26, D30).

Turn flow (implemented once, in ``table.py``). Seats are numbered in turn order; finished players
are skipped.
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

This module adds the cards: which ones each player holds, which are in the stack, which were set
aside, and which cards the callable play really was. Card moves follow the table's events.
"""

from dataclasses import dataclass, replace

import numpy as np

from bluffnash.engine import cards as C
from bluffnash.engine.actions import PASS, Action, Challenge, Pass, Play
from bluffnash.engine.events import RevealEvent, SetAsideEvent
from bluffnash.engine.house import table as T
from bluffnash.engine.house.events import HouseEvent
from bluffnash.engine.house.rules import HouseRules
from bluffnash.engine.house.table import Table, place_scores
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
    """The most recent play of the round, with its real cards: the only one that can be called."""

    player: int
    play: Play


@dataclass(frozen=True, slots=True)
class HouseState:
    table: Table
    hands: tuple[C.Counts, ...]
    pile: C.Counts
    discard: C.Counts
    """Stacks set aside after everyone passed: out of play for the rest of the game."""
    last_cards: C.Counts | None
    """The real cards of the callable play (``table.last``); None when there is none."""
    hand_log: tuple[tuple[HandChange, ...], ...]
    """Per player, private: their hand after each change, keyed by public events so far."""

    def __deepcopy__(self, memo: dict[int, object]) -> "HouseState":
        return self  # immutable

    # Public facts, read from the table.
    @property
    def config(self) -> HouseRules:
        return self.table.config

    @property
    def current_player(self) -> int:
        return self.table.current_player

    @property
    def round_rank(self) -> int | None:
        return self.table.round_rank

    @property
    def finished(self) -> tuple[int, ...]:
        return self.table.finished

    @property
    def turn(self) -> int:
        return self.table.turn

    @property
    def history(self) -> tuple[HouseEvent, ...]:
        return self.table.history

    @property
    def is_terminal(self) -> bool:
        return self.table.is_terminal

    @property
    def in_play(self) -> tuple[int, ...]:
        return self.table.in_play

    @property
    def hand_sizes(self) -> tuple[int, ...]:
        return tuple(C.total(hand) for hand in self.hands)

    @property
    def last(self) -> LastPlay | None:
        public = self.table.last
        if public is None or self.last_cards is None:
            return None
        return LastPlay(public.player, Play(self.last_cards, public.claim))

    def places(self) -> tuple[float, ...]:
        return self.table.places()

    def returns(self) -> tuple[float, ...]:
        return self.table.returns()


# --- setup -------------------------------------------------------------------------------------


def deal(config: HouseRules, rng: np.random.Generator, first_player: int) -> tuple[C.Counts, ...]:
    """Shuffle and deal every card in ``table.deal_order``."""
    deck = np.repeat(np.arange(config.num_ranks), config.num_suits)
    rng.shuffle(deck)
    seats: list[list[int]] = [[] for _ in range(config.num_players)]
    for seat, rank in zip(T.deal_order(config, first_player), deck.tolist(), strict=True):
        seats[seat].append(rank)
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
    sizes = tuple(C.total(hand) for hand in hands)
    if any(size == 0 for size in sizes):
        raise ValueError("every player must start with cards")
    return HouseState(
        table=T.new_table(config, sizes, first_player, C.total(out)),
        hands=tuple(hands),
        pile=C.zeros(r),
        discard=out,
        last_cards=None,
        hand_log=tuple(((0, hand),) for hand in hands),
    )


def new_random_game(config: HouseRules, rng: np.random.Generator) -> HouseState:
    """A random starter, then a random deal."""
    first = int(rng.integers(config.num_players))
    return new_game(config, deal(config, rng, first), first)


# --- legal actions -----------------------------------------------------------------------------


def legal_actions(state: HouseState) -> list[Action]:
    """All legal actions for ``state.current_player``, in a fixed deterministic order."""
    t = state.table
    if t.is_terminal:
        return []
    hand = state.hands[t.current_player]
    actions: list[Action] = [Challenge()] if T.can_call(t) else []
    actions += [
        Play(cards, claim)
        for claim in T.claimable(t)
        for size in T.play_sizes(t)
        for cards in C.sub_multisets(hand, size)
    ]
    if T.can_pass(t):
        actions.append(PASS)
    return actions


def is_legal(state: HouseState, action: Action) -> bool:
    """Same answer as ``action in legal_actions(state)``, without listing every action."""
    t = state.table
    if isinstance(action, Challenge):
        return T.can_call(t)
    if isinstance(action, Pass):
        return T.can_pass(t)
    if not isinstance(action, Play):
        return False
    return (
        len(action.cards) == t.config.num_ranks
        and all(c >= 0 for c in action.cards)
        and T.play_is_legal(t, action.size, action.claim)
        and C.contains(state.hands[t.current_player], action.cards)
    )


# --- transitions -------------------------------------------------------------------------------


def apply(state: HouseState, action: Action) -> HouseState:
    """Return the state after ``action``. Raises ``IllegalActionError`` for an illegal action."""
    if not is_legal(state, action):
        raise IllegalActionError(f"{action} is not legal for player {state.current_player}")
    if isinstance(action, Play):
        new = _apply_play(state, action)
    elif isinstance(action, Challenge):
        assert state.last_cards is not None
        new = _move_cards(state, T.apply_call(state.table, state.last_cards))
    else:
        new = _move_cards(state, T.apply_pass(state.table))
    return _log_hand_changes(state, new)


def _with_hand(hands: tuple[C.Counts, ...], player: int, hand: C.Counts) -> tuple[C.Counts, ...]:
    return (*hands[:player], hand, *hands[player + 1 :])


def _apply_play(state: HouseState, play: Play) -> HouseState:
    p = state.current_player
    return replace(
        state,
        table=T.apply_play(state.table, play.size, play.claim),
        hands=_with_hand(state.hands, p, C.sub(state.hands[p], play.cards)),
        pile=C.add(state.pile, play.cards),
        last_cards=play.cards,
    )


def _move_cards(state: HouseState, table: Table) -> HouseState:
    """Move the stack as the table's new events say: to a call's taker, or out of play."""
    new = replace(state, table=table)
    for event in table.history[len(state.history) :]:
        if isinstance(event, RevealEvent):
            taker = event.taker
            new = replace(
                new,
                hands=_with_hand(new.hands, taker, C.add(new.hands[taker], new.pile)),
                pile=C.zeros(len(new.pile)),
            )
        elif isinstance(event, SetAsideEvent):
            new = replace(new, discard=C.add(new.discard, new.pile), pile=C.zeros(len(new.pile)))
    return new if table.last is not None else replace(new, last_cards=None)


def _log_hand_changes(before: HouseState, after: HouseState) -> HouseState:
    if after.hands == before.hands:
        return after
    seen = len(after.history)
    log = tuple(
        entries if new == old else (*entries, (seen, new))
        for entries, old, new in zip(after.hand_log, before.hands, after.hands, strict=True)
    )
    return replace(after, hand_log=log)
