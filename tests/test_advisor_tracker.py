"""The advisor's tracker: one player's view of a real game, built from what they enter.

Small deck (ranks A 2 3 4, four suits = 16 cards), 3 seats; you are seat 0. Seat 2 starts, so
the deal goes 0, 1, 2, 0, ... and the sizes are 6, 5, 5.
"""

import pytest

from bluffnash.advisor.tracker import (
    Call,
    InputError,
    MyPlay,
    Pass,
    Session,
    TheirPlay,
    Tracker,
    apply,
    new_tracker,
    pickup_needed,
)
from bluffnash.engine import cards as C
from bluffnash.engine.events import RevealEvent, SetAsideEvent
from bluffnash.engine.house.rules import HouseRules

R = 4
CONFIG = HouseRules(num_players=3, num_ranks=R, num_suits=4)


def h(*ranks: int) -> C.Counts:
    return C.from_ranks(list(ranks), R)


MY_HAND = h(0, 0, 1, 2, 3, 3)  # A A 2 3 4 4


def start() -> Tracker:
    return new_tracker(CONFIG, me=0, first_player=2, hand=MY_HAND)


def run(t: Tracker, *inputs: object) -> Tracker:
    for i in inputs:
        t = apply(t, i)  # type: ignore[arg-type]
    return t


def test_new_tracker_knows_everyones_hand_size_from_the_deal() -> None:
    t = start()
    assert t.table.hand_sizes == (6, 5, 5)
    assert t.table.current_player == 2
    with pytest.raises(InputError, match="6 cards"):
        new_tracker(CONFIG, me=0, first_player=2, hand=h(0, 1))


def test_friends_plays_only_need_count_and_rank() -> None:
    t = run(start(), TheirPlay(2, 1))  # seat 2 leads two 2s
    assert t.table.hand_sizes == (6, 5, 3)
    assert t.table.round_rank == 1
    with pytest.raises(InputError, match="your turn"):
        apply(t, TheirPlay(1, 1))  # seat 0 is to act: that's you
    t = run(t, MyPlay(h(1), 1))
    with pytest.raises(InputError, match="claim"):
        apply(t, TheirPlay(1, 3))  # the round's rank is 2
    with pytest.raises(InputError, match="1 to 4"):
        apply(t, TheirPlay(5, 1))


def test_your_play_leaves_your_hand_and_must_be_cards_you_hold() -> None:
    t = run(start(), TheirPlay(2, 1))
    with pytest.raises(InputError, match="don't hold"):
        apply(t, MyPlay(h(1, 1), 1))
    t = apply(t, MyPlay(h(1, 3), 1))  # a 2 and a 4, claimed as 2s
    assert t.hand == h(0, 0, 2, 3)
    assert t.table.hand_sizes[0] == 4


def test_calling_a_friend_needs_the_flipped_cards() -> None:
    t = run(start(), TheirPlay(2, 1), Pass())
    t = apply(t, Pass())  # seat 1 passes: seat 2's extra chance
    t = apply(t, TheirPlay(1, 1))  # seat 2 adds one more 2; seat 0 to act
    with pytest.raises(InputError, match="flipped"):
        apply(t, Call())
    t = apply(t, Call(revealed=h(2)))  # it was a 3: seat 2 takes the stack, you lead
    assert t.table.history[-1] == RevealEvent(2, 0, h(2), True, 2)
    assert t.table.hand_sizes == (6, 5, 5)
    assert t.table.current_player == 0


def test_picking_up_asks_only_for_the_cards_you_did_not_know() -> None:
    t = run(start(), TheirPlay(2, 1), MyPlay(h(1), 1))  # stack: 2 unknown, your 2
    assert pickup_needed(t, h(1)) == 0  # seat 1 would be calling your true 2: it takes the stack
    t = apply(t, TheirPlay(1, 1))  # seat 1 adds one; seat 2 to act
    t = apply(t, Pass())
    # seat 0 to act: you call seat 1's single card, it was a true 2, so you take the stack
    assert pickup_needed(t, h(1)) == 2  # seat 2's two cards are new to you
    with pytest.raises(InputError, match="2 cards you picked up"):
        apply(t, Call(revealed=h(1)))
    t = apply(t, Call(revealed=h(1), pickup=h(0, 2)))
    # hand: A A 3 4 4 (after playing the 2) + your 2 back + revealed 2 + A 3 picked up
    assert t.hand == C.add(h(0, 0, 2, 3, 3), h(1, 1, 0, 2))
    assert t.table.hand_sizes[0] == C.total(t.hand)


def test_your_own_play_reveals_itself_when_called() -> None:
    t = run(start(), TheirPlay(2, 1), MyPlay(h(3), 1))  # you bluff a 4 as a 2
    t = apply(t, Call(pickup=h(0, 1)))  # seat 1 calls; you take back 3 cards, 2 unknown
    reveal = t.table.history[-1]
    assert isinstance(reveal, RevealEvent)
    assert reveal.cards == h(3)
    assert reveal.taker == 0
    assert t.hand == C.add(h(0, 0, 1, 2, 3), h(3, 0, 1))


def test_more_copies_than_exist_is_an_input_error() -> None:
    # seat 2 claims two 4s, you pass, seat 1 adds one 4, seat 2 passes, you call seat 1
    t = run(start(), TheirPlay(2, 3), Pass(), TheirPlay(1, 3), Pass())
    # a true 4 means you take the stack; you hold two 4s, so seat 2's cards can't both be 4s
    with pytest.raises(InputError, match="more 4s"):
        apply(t, Call(revealed=h(3), pickup=h(3, 3)))
    t = apply(t, Call(revealed=h(3), pickup=h(3, 0)))
    assert t.hand[3] == 4


def test_set_aside_stacks_remember_your_cards_in_them() -> None:
    t = run(start(), TheirPlay(2, 1), MyPlay(h(1), 1), Pass(), Pass(), Pass())
    assert isinstance(t.table.history[-1], SetAsideEvent)
    assert t.known_out == h(1)
    assert t.table.discard_size == 3


def test_undo_steps_back_exactly() -> None:
    s = Session.start(start())
    s = s.apply(TheirPlay(2, 1)).apply(MyPlay(h(1), 1))
    assert s.current.hand == h(0, 0, 2, 3, 3)
    s = s.undo()
    assert s.current.hand == MY_HAND
    assert s.current.table.current_player == 0
    assert s.undo().undo().current == start()  # undo past the start stays at the start
