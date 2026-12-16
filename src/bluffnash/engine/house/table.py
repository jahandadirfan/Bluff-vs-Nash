"""The public table: the house rules' turn flow, computed from what everyone can see (D30).

Who acts next, who finishes, when a stack is set aside and how the game ends depend only on public
facts: hand sizes, the stack's size, the callable play's size and claim, and, at a call, the
revealed cards. This module is the single implementation of that flow. ``state.HouseState`` adds
the cards on top, and the advisor's tracker drives the same functions from one player's inputs, so
both follow identical rules.
"""

from dataclasses import dataclass, replace

from bluffnash.engine import cards as C
from bluffnash.engine.events import (
    ChallengeEvent,
    PassEvent,
    PlayEvent,
    RevealEvent,
    SetAsideEvent,
)
from bluffnash.engine.house.events import FinishEvent, HouseEvent
from bluffnash.engine.house.rules import HouseRules
from bluffnash.engine.state import IllegalActionError


@dataclass(frozen=True, slots=True)
class PublicPlay:
    """The callable play as everyone sees it: who, how many cards, which rank. Not the cards."""

    player: int
    count: int
    claim: int


@dataclass(frozen=True, slots=True)
class Table:
    config: HouseRules
    hand_sizes: tuple[int, ...]
    pile_size: int
    discard_size: int
    """Cards in stacks set aside after everyone passed: out of play for the rest of the game."""
    current_player: int
    round_rank: int | None
    """The rank every play this round claims; None while the leader chooses."""
    last: PublicPlay | None
    finished: tuple[int, ...]
    """Players whose finish is confirmed, in finishing order."""
    turn: int
    history: tuple[HouseEvent, ...]

    @property
    def is_terminal(self) -> bool:
        n = self.config.num_players
        return len(self.finished) >= n - 1 or self.turn >= self.config.max_turns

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


def place_scores(num_players: int) -> tuple[float, ...]:
    """Score for 1st, 2nd, ... place: evenly spaced from +1 to -1, summing to zero."""
    n = num_players
    return tuple((n + 1 - 2 * k) / (n - 1) for k in range(1, n + 1))


# --- setup -------------------------------------------------------------------------------------


def deal_order(config: HouseRules, first_player: int) -> list[int]:
    """The seat that receives each card of the deck in turn: one at a time, starting with the seat
    after the starter, so the seats after the starter get any extra cards."""
    n = config.num_players
    return [(first_player + 1 + i) % n for i in range(config.deck_size)]


def deal_sizes(config: HouseRules, first_player: int) -> tuple[int, ...]:
    order = deal_order(config, first_player)
    return tuple(order.count(p) for p in range(config.num_players))


def new_table(
    config: HouseRules, hand_sizes: tuple[int, ...], first_player: int, discard_size: int = 0
) -> Table:
    n = config.num_players
    if len(hand_sizes) != n or any(size <= 0 for size in hand_sizes):
        raise ValueError(f"need {n} hand sizes, each at least 1")
    if sum(hand_sizes) + discard_size != config.deck_size:
        raise ValueError(f"hands and set-aside cards must add up to {config.deck_size}")
    if not 0 <= first_player < n:
        raise ValueError(f"first_player must be in [0, {n})")
    return Table(config, tuple(hand_sizes), 0, discard_size, first_player, None, None, (), 0, ())


# --- legal moves -------------------------------------------------------------------------------


def lead_sizes(t: Table) -> range:
    cfg = t.config
    held = t.hand_sizes[t.current_player]
    if held >= cfg.lead_min:
        return range(cfg.lead_min, min(cfg.lead_max, held) + 1)
    someone_can_lead = any(t.hand_sizes[p] >= cfg.lead_min for p in t.in_play)
    return range(0) if someone_can_lead else range(1, held + 1)


def play_sizes(t: Table) -> range:
    """How many cards the player to act may play now (empty if they can't play)."""
    if t.round_rank is None:
        return lead_sizes(t)
    cfg = t.config
    return range(cfg.add_min, min(cfg.add_max, t.hand_sizes[t.current_player]) + 1)


def claimable(t: Table) -> range:
    if t.round_rank is None:
        return range(t.config.num_ranks)
    return range(t.round_rank, t.round_rank + 1)


def can_call(t: Table) -> bool:
    return not t.is_terminal and t.last is not None and t.last.player != t.current_player


def can_pass(t: Table) -> bool:
    return not t.is_terminal and (t.round_rank is not None or len(lead_sizes(t)) == 0)


def play_is_legal(t: Table, size: int, claim: int) -> bool:
    return not t.is_terminal and size in play_sizes(t) and claim in claimable(t)


# --- transitions -------------------------------------------------------------------------------


def apply_play(t: Table, size: int, claim: int) -> Table:
    """The player to act plays ``size`` cards face down claiming ``claim``."""
    if not play_is_legal(t, size, claim):
        raise IllegalActionError(f"player {t.current_player} cannot play {size} claiming {claim}")
    p = t.current_player
    new = t
    prev = t.last
    if prev is not None and prev.player != p and t.hand_sizes[prev.player] == 0:
        new = _finish(new, prev.player)  # their last play is covered: it can't be called now
    sizes = _with(new.hand_sizes, p, new.hand_sizes[p] - size)
    new = replace(
        new,
        hand_sizes=sizes,
        pile_size=new.pile_size + size,
        round_rank=claim,
        last=PublicPlay(p, size, claim),
        history=(*new.history, PlayEvent(p, size, claim)),
    )
    return replace(new, current_player=_next_in_play(new, p), turn=t.turn + 1)


def apply_call(t: Table, revealed: C.Counts) -> Table:
    """The player to act calls the most recent play, whose cards turn out to be ``revealed``."""
    last = t.last
    if not can_call(t) or last is None:
        raise IllegalActionError(f"player {t.current_player} cannot call now")
    if len(revealed) != t.config.num_ranks or C.total(revealed) != last.count:
        raise IllegalActionError(f"the revealed cards must be the {last.count} played")
    caller, claimer = t.current_player, last.player
    lie = revealed[last.claim] != last.count
    taker = claimer if lie else caller
    new = replace(
        t,
        hand_sizes=_with(t.hand_sizes, taker, t.hand_sizes[taker] + t.pile_size),
        pile_size=0,
        history=(
            *t.history,
            ChallengeEvent(caller),
            RevealEvent(claimer, caller, tuple(revealed), lie, taker),
        ),
        turn=t.turn + 1,
    )
    if not lie and t.hand_sizes[claimer] == 0:
        new = _finish(new, claimer)
    winner = caller if lie else claimer
    leader = winner if winner not in new.finished else _next_in_play(new, winner)
    return _new_round(new, leader)


def apply_pass(t: Table) -> Table:
    if not can_pass(t):
        raise IllegalActionError(f"player {t.current_player} cannot pass now")
    p = t.current_player
    new = replace(t, history=(*t.history, PassEvent(p)), turn=t.turn + 1)
    last = t.last
    if last is None:  # a leader who can't lead
        return replace(new, current_player=_next_in_play(new, p))
    if last.player == p:  # the last player declined their extra chance
        return _set_aside(new, p)
    nxt = _next_in_play(new, p)
    if nxt != last.player or new.hand_sizes[nxt] > 0:
        return replace(new, current_player=nxt)  # next player, or the extra chance
    new = _finish(new, nxt)  # everyone passed on their last cards
    return new if new.is_terminal else _set_aside(new, nxt)


def _with(values: tuple[int, ...], index: int, value: int) -> tuple[int, ...]:
    return (*values[:index], value, *values[index + 1 :])


def _next_in_play(t: Table, player: int) -> int:
    """The next unfinished seat after ``player`` in turn order."""
    n = t.config.num_players
    for step in range(1, n + 1):
        seat = (player + step) % n
        if seat not in t.finished:
            return seat
    raise AssertionError("no player left in play")


def _finish(t: Table, player: int) -> Table:
    finished = (*t.finished, player)
    return replace(t, finished=finished, history=(*t.history, FinishEvent(player, len(finished))))


def _new_round(t: Table, leader: int) -> Table:
    return replace(t, current_player=leader, round_rank=None, last=None)


def _set_aside(t: Table, after: int) -> Table:
    """Everyone passed: the stack leaves play and the next player after ``after`` leads."""
    leader = _next_in_play(t, after)
    new = replace(
        t,
        discard_size=t.discard_size + t.pile_size,
        pile_size=0,
        history=(*t.history, SetAsideEvent(t.pile_size, leader)),
    )
    return _new_round(new, leader)
