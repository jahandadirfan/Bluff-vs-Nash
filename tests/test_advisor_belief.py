"""Card counting: the particle filter over cards you can't see.

The tiny games below have exact answers worked out by hand. Most use ``RANDOM_PLAY`` (a play is
a random draw from the hand, so claims carry no information); the last uses the claim model.
Deck: A 2 3, two suits (6 cards), 3 seats, you are seat 0, seat 2 starts, so everyone holds 2.
You hold A and 2; seats 1 and 2 split A 2 3 3 between them.
"""

import numpy as np
import pytest

from bluffnash.advisor.belief import (
    RANDOM_PLAY,
    Belief,
    PlayModel,
    check_belief,
    new_belief,
    p_can_be_true,
    p_lie,
    update,
)
from bluffnash.advisor.tracker import (
    Call,
    Input,
    MyPlay,
    Pass,
    TheirPlay,
    Tracker,
    apply,
    new_tracker,
)
from bluffnash.engine import cards as C
from bluffnash.engine.house.rules import HouseRules

TINY = HouseRules(num_players=3, num_ranks=3, num_suits=2, lead_min=1)
A, TWO, THREE = 0, 1, 2
MC_TOLERANCE = 0.04  # 4000 particles: standard error under 0.01


def h(*ranks: int, r: int = 3) -> C.Counts:
    return C.from_ranks(list(ranks), r)


def run(
    tracker: Tracker,
    *entries: Input,
    seed: int = 0,
    particles: int = 4000,
    model: PlayModel = RANDOM_PLAY,
) -> tuple[Tracker, Belief]:
    rng = np.random.default_rng(seed)
    belief = new_belief(tracker, rng, particles, model)
    check_belief(belief, tracker)
    for entry in entries:
        after = apply(tracker, entry)
        belief = update(belief, tracker, entry, after, rng)
        tracker = after
        check_belief(belief, tracker)
    return tracker, belief


def tiny() -> Tracker:
    return new_tracker(TINY, me=0, first_player=2, hand=h(A, TWO))


def test_a_claim_is_judged_by_the_cards_left_unseen() -> None:
    t, b = run(tiny(), TheirPlay(1, THREE))
    # seat 2 holds a 3 unless it holds exactly A and 2: 1 deal in 6
    assert p_can_be_true(b, t) == pytest.approx(5 / 6, abs=MC_TOLERANCE)


def test_a_revealed_card_teaches_what_the_rest_of_the_hand_was() -> None:
    # seat 2 shows a true 3, seat 1 takes it, seat 2 leads its last card as an A
    t, b = run(tiny(), TheirPlay(1, THREE), Pass(), Call(revealed=h(THREE)), TheirPlay(1, A))
    assert p_can_be_true(b, t) == pytest.approx(1 / 3, abs=MC_TOLERANCE)


def test_cards_you_pick_up_teach_who_held_what() -> None:
    # seat 2 plays one, seat 1 adds one, you call seat 1: a true 3, so you pick up seat 2's card
    # (a 2). Seat 1 leads its last card as an A: true in half the deals that fit.
    t, b = run(
        tiny(),
        TheirPlay(1, THREE),
        Pass(),
        TheirPlay(1, THREE),
        Pass(),
        Call(revealed=h(THREE), pickup=h(TWO)),
        TheirPlay(1, A),
    )
    assert p_can_be_true(b, t) == pytest.approx(1 / 2, abs=MC_TOLERANCE)


def test_a_claim_needing_more_copies_than_are_unseen_is_a_certain_lie() -> None:
    config = HouseRules(num_players=3, num_ranks=4, num_suits=4)
    t = new_tracker(config, me=0, first_player=2, hand=h(0, 0, 1, 2, 3, 3, r=4))
    t, b = run(t, TheirPlay(3, 3), particles=500)  # three 4s: you hold two of the four
    assert p_can_be_true(b, t) == 0.0


def test_your_own_play_has_no_bluff_chance_to_show() -> None:
    t, b = run(tiny(), TheirPlay(1, THREE), MyPlay(h(A), THREE), particles=200)
    assert p_can_be_true(b, t) is None


def test_same_seed_same_belief() -> None:
    entries = (TheirPlay(1, THREE), Pass(), Call(revealed=h(THREE)))
    _, b1 = run(tiny(), *entries, seed=7, particles=300)
    _, b2 = run(tiny(), *entries, seed=7, particles=300)
    assert np.array_equal(b1.pools, b2.pools)
    assert np.array_equal(b1.weights, b2.weights)


def test_a_claim_is_evidence_that_the_player_holds_the_rank() -> None:
    # Leading model with able_bluff 0.2: an honest leader names a rank they hold, at random; a
    # bluffer names any of the 3 ranks. Seat 2's possible hands (A2, A3, 23, 33 with chances
    # 1/6, 2/6, 2/6, 1/6) make a "3" lead with chances 0.2/3, 0.4 + 0.2/3 (twice), 0.8 + 0.2/3.
    # So the lead is honest-able with chance 0.4556 / 0.4667 = 0.976 (0.833 by counting alone),
    # and a bluff with chance 0.0714.
    t, b = run(tiny(), TheirPlay(1, THREE), model=PlayModel(stuck_bluff=0.5, able_bluff=0.2))
    assert p_can_be_true(b, t) == pytest.approx(0.976, abs=MC_TOLERANCE)
    assert p_lie(b, t) == pytest.approx(0.0714, abs=MC_TOLERANCE)


def test_sampling_never_claims_certainty_that_counting_cannot_prove() -> None:
    config = HouseRules(num_players=3, num_ranks=4, num_suits=4)
    t = new_tracker(config, me=0, first_player=2, hand=h(0, 0, 1, 2, 3, 3, r=4))
    t, b = run(t, TheirPlay(2, 3), particles=20)  # two 4s: possible, if rare
    p = p_can_be_true(b, t)
    assert p is not None
    assert 0.0 < p < 1.0
