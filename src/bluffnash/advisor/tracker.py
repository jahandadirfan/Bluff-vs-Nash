"""The tracker: your view of a real game, built from what you enter (D29, D30).

You enter your hand once, then each move as it happens: a friend's play is just its size and
claim, your own play is the cards you put down, and a call needs the flipped cards (yours fill
in by themselves). The public turn flow is ``engine.house.table``, the same code the engine runs,
so an entry the rules don't allow is refused with a message saying why.

Your hand keeps itself up to date. When you pick up a stack, the tracker already knows your own
cards in it and any flipped ones, and asks only for the rest. Every input returns a new tracker
(immutable), so undo is just going back one; ``Session`` keeps that history.
"""

from dataclasses import dataclass, replace
from typing import Self

from bluffnash.engine import cards as C
from bluffnash.engine.cards import rank_name
from bluffnash.engine.events import RevealEvent, SetAsideEvent
from bluffnash.engine.house import table as T
from bluffnash.engine.house.observation import HouseObservation
from bluffnash.engine.house.rules import HouseRules
from bluffnash.engine.house.table import Table
from bluffnash.engine.state import HandChange, IllegalActionError


class InputError(ValueError):
    """An entry that can't have happened. ``str(error)`` is shown to the user."""


@dataclass(frozen=True, slots=True)
class MyPlay:
    cards: C.Counts
    claim: int


@dataclass(frozen=True, slots=True)
class TheirPlay:
    count: int
    claim: int


@dataclass(frozen=True, slots=True)
class Pass:
    pass


@dataclass(frozen=True, slots=True)
class Call:
    """The player to act calls the latest play. ``revealed``: the flipped cards (leave out when
    the play was yours). ``pickup``: when the stack comes to you, the cards in it you didn't
    already know about (``pickup_needed`` says how many)."""

    revealed: C.Counts | None = None
    pickup: C.Counts | None = None


Input = MyPlay | TheirPlay | Pass | Call


@dataclass(frozen=True, slots=True)
class Segment:
    """One play in the current stack: who, how many, and the cards if you know them."""

    player: int
    count: int
    cards: C.Counts | None


@dataclass(frozen=True, slots=True)
class Transfer:
    """A stack went to another player: the cards in it you knew, and how many you didn't.
    The belief model (card counting) uses these."""

    event: int
    player: int
    known: C.Counts
    unknown: int


@dataclass(frozen=True, slots=True)
class Tracker:
    me: int
    table: Table
    hand: C.Counts
    stack: tuple[Segment, ...]
    known_out: C.Counts
    """Your own cards in stacks that were set aside."""
    transfers: tuple[Transfer, ...]
    hand_log: tuple[HandChange, ...]

    def observation(self) -> HouseObservation:
        """Exactly what the engine's ``observe`` gives this seat in the real game."""
        t = self.table
        return HouseObservation(
            player=self.me,
            config=t.config,
            current_player=t.current_player,
            hand=self.hand,
            hand_sizes=t.hand_sizes,
            pile_size=t.pile_size,
            discard_size=t.discard_size,
            round_rank=t.round_rank,
            last=t.last,
            finished=t.finished,
            turn=t.turn,
            history=t.history,
            hand_log=self.hand_log,
        )


def new_tracker(config: HouseRules, me: int, first_player: int, hand: C.Counts) -> Tracker:
    sizes = T.deal_sizes(config, first_player)
    if not 0 <= me < config.num_players:
        raise InputError(f"seat {me} is not at this table")
    if len(hand) != config.num_ranks or any(c < 0 or c > config.num_suits for c in hand):
        raise InputError("that hand isn't possible with this deck")
    if C.total(hand) != sizes[me]:
        raise InputError(f"you were dealt {sizes[me]} cards, but {C.total(hand)} were entered")
    zeros = C.zeros(config.num_ranks)
    return Tracker(
        me=me,
        table=T.new_table(config, sizes, first_player),
        hand=hand,
        stack=(),
        known_out=zeros,
        transfers=(),
        hand_log=((0, hand),),
    )


def apply(tracker: Tracker, entry: Input) -> Tracker:
    """The tracker after one entry. Raises ``InputError`` (with a readable reason) if the entry
    can't have happened."""
    if tracker.table.is_terminal:
        raise InputError("the game is over")
    match entry:
        case MyPlay():
            new = _my_play(tracker, entry)
        case TheirPlay():
            new = _their_play(tracker, entry)
        case Pass():
            new = _pass(tracker)
        case Call():
            new = _call(tracker, entry)
    if new.hand != tracker.hand:
        new = replace(new, hand_log=(*new.hand_log, (len(new.table.history), new.hand)))
    return new


def pickup_needed(tracker: Tracker, revealed: C.Counts) -> int:
    """If the player to act calls and the flipped cards are ``revealed``: how many cards you'd pick
    up without knowing them. Zero when the stack wouldn't come to you."""
    last = tracker.table.last
    if last is None or C.total(revealed) != last.count:
        return 0
    lie = revealed[last.claim] != last.count
    taker = last.player if lie else tracker.table.current_player
    if taker != tracker.me:
        return 0
    return sum(s.count for s in tracker.stack[:-1] if s.cards is None)


# --- entries -----------------------------------------------------------------------------------


def _name(tracker: Tracker, seat: int) -> str:
    return "you" if seat == tracker.me else f"seat {seat}"


def _check_play(tracker: Tracker, count: int, claim: int) -> None:
    t = tracker.table
    sizes, claims = T.play_sizes(t), T.claimable(t)
    who = _name(tracker, t.current_player)
    if claim not in claims:
        rank = rank_name(claims[0]) if len(claims) == 1 else "any rank"
        raise InputError(f"this round's claim is {rank}")
    if count not in sizes:
        span = f"{sizes[0]} to {sizes[-1]}" if len(sizes) else "no"
        raise InputError(f"{who} can play {span} cards now")


def _my_play(tracker: Tracker, entry: MyPlay) -> Tracker:
    t = tracker.table
    if t.current_player != tracker.me:
        raise InputError(f"it's {_name(tracker, t.current_player)}'s turn, not yours")
    if len(entry.cards) != t.config.num_ranks or not C.contains(tracker.hand, entry.cards):
        raise InputError("you don't hold those cards")
    _check_play(tracker, C.total(entry.cards), entry.claim)
    return replace(
        tracker,
        table=T.apply_play(t, C.total(entry.cards), entry.claim),
        hand=C.sub(tracker.hand, entry.cards),
        stack=(*tracker.stack, Segment(tracker.me, C.total(entry.cards), entry.cards)),
    )


def _their_play(tracker: Tracker, entry: TheirPlay) -> Tracker:
    t = tracker.table
    if t.current_player == tracker.me:
        raise InputError("it's your turn: enter the cards you played")
    _check_play(tracker, entry.count, entry.claim)
    return replace(
        tracker,
        table=T.apply_play(t, entry.count, entry.claim),
        stack=(*tracker.stack, Segment(t.current_player, entry.count, None)),
    )


def _pass(tracker: Tracker) -> Tracker:
    try:
        table = T.apply_pass(tracker.table)
    except IllegalActionError as err:
        raise InputError(f"{_name(tracker, tracker.table.current_player)} can't pass now") from err
    new = replace(tracker, table=table)
    if any(isinstance(e, SetAsideEvent) for e in table.history[len(tracker.table.history) :]):
        mine = [s.cards for s in tracker.stack if s.player == tracker.me and s.cards is not None]
        out = tracker.known_out
        for cards in mine:
            out = C.add(out, cards)
        new = replace(new, stack=(), known_out=out)
    return new


def _call(tracker: Tracker, entry: Call) -> Tracker:
    t = tracker.table
    last = t.last
    if last is None or not T.can_call(t):
        raise InputError(f"{_name(tracker, t.current_player)} can't call now")
    segment = tracker.stack[-1]
    revealed = segment.cards if segment.cards is not None else entry.revealed
    if revealed is None:
        raise InputError(f"enter the {last.count} flipped cards")
    if len(revealed) != t.config.num_ranks or C.total(revealed) != last.count:
        raise InputError(f"the flipped cards must be the {last.count} that were played")
    if segment.cards is not None and entry.revealed not in (None, segment.cards):
        raise InputError("that was your play: the flipped cards are the ones you put down")
    table = T.apply_call(t, revealed)
    reveal = next(e for e in table.history[len(t.history) :] if isinstance(e, RevealEvent))
    stack = (*tracker.stack[:-1], Segment(segment.player, segment.count, revealed))
    known = C.zeros(t.config.num_ranks)
    for s in stack:
        if s.cards is not None:
            known = C.add(known, s.cards)
    unknown = sum(s.count for s in stack if s.cards is None)
    new = replace(tracker, table=table, stack=())
    if reveal.taker != tracker.me:
        transfer = Transfer(len(table.history), reveal.taker, known, unknown)
        _check_counts(tracker, C.add(tracker.hand, C.add(tracker.known_out, known)))
        return replace(new, transfers=(*tracker.transfers, transfer))
    pickup = entry.pickup if entry.pickup is not None else C.zeros(t.config.num_ranks)
    if len(pickup) != t.config.num_ranks or C.total(pickup) != unknown:
        raise InputError(f"enter the {unknown} cards you picked up that you didn't know")
    hand = C.add(tracker.hand, C.add(known, pickup))
    _check_counts(tracker, C.add(hand, tracker.known_out))
    return replace(new, hand=hand)


def _check_counts(tracker: Tracker, seen: C.Counts) -> None:
    """Cards you can account for (your hand, your set-aside cards, the stack's known cards)
    can't include more copies of a rank than the deck has."""
    suits = tracker.table.config.num_suits
    for rank, count in enumerate(seen):
        if count > suits:
            raise InputError(
                f"that makes {count} {rank_name(rank)}s: more {rank_name(rank)}s than the deck has"
            )


# --- undo --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Session:
    """A tracker with its history, for undo."""

    states: tuple[Tracker, ...]

    @classmethod
    def start(cls, tracker: Tracker) -> Self:
        return cls((tracker,))

    @property
    def current(self) -> Tracker:
        return self.states[-1]

    def apply(self, entry: Input) -> "Session":
        return Session((*self.states, apply(self.current, entry)))

    def undo(self) -> "Session":
        return self if len(self.states) == 1 else Session(self.states[:-1])
