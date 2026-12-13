"""Scenario tests for the house rules (D26), one per rule, on small decks with explicit deals.

Hands are written as rank lists: ``h(0, 0, 1)`` is A A 2. Seats are numbered in turn order
(anticlockwise at the table).
"""

import numpy as np
import pytest

from bluffnash.engine import cards as C
from bluffnash.engine.actions import CHALLENGE, PASS, Action, Challenge, Pass, Play
from bluffnash.engine.events import ChallengeEvent, PlayEvent, RevealEvent, SetAsideEvent
from bluffnash.engine.house.events import FinishEvent
from bluffnash.engine.house.rules import HouseRules, house_config
from bluffnash.engine.house.state import (
    HouseState,
    IllegalActionError,
    apply,
    deal,
    is_legal,
    legal_actions,
    new_game,
    new_random_game,
)

R = 4  # ranks in the small test deck (A 2 3 4), 4 suits each = 16 cards
SMALL3 = HouseRules(num_players=3, num_ranks=R, num_suits=4)


def h(*ranks: int) -> C.Counts:
    return C.from_ranks(list(ranks), R)


def play(cards: C.Counts, claim: int) -> Play:
    return Play(cards, claim)


def run(state: HouseState, *actions: Action) -> HouseState:
    for action in actions:
        state = apply(state, action)
    return state


# Seat 0: A A A 2 2 | seat 1: A 2 2 3 3 4 | seat 2: 3 3 4 4 4  (16 cards, 4 of each rank)
HANDS = (h(0, 0, 0, 1, 1), h(0, 1, 1, 2, 2, 3), h(2, 2, 3, 3, 3))


def start(first: int = 0, hands: tuple[C.Counts, ...] = HANDS) -> HouseState:
    return new_game(SMALL3, hands, first_player=first)


# --- setup -------------------------------------------------------------------------------------


def test_full_deck_is_dealt_evenly_starting_left_of_the_starter() -> None:
    config = house_config(num_players=7)
    hands = deal(config, np.random.default_rng(0), first_player=2)
    sizes = [C.total(hand) for hand in hands]
    assert sum(sizes) == 52
    # 52 = 7 * 7 + 3: the three seats after the starter get the extra card
    assert sizes == [7, 7, 7, 8, 8, 8, 7]
    assert tuple(sum(col) for col in zip(*hands, strict=True)) == (4,) * 13


def test_random_game_picks_a_random_starter() -> None:
    starters = {
        new_random_game(house_config(num_players=5), np.random.default_rng(seed)).current_player
        for seed in range(40)
    }
    assert starters == set(range(5))


def test_new_game_rejects_a_deal_that_loses_cards() -> None:
    with pytest.raises(ValueError, match="exactly 4"):
        new_game(SMALL3, (h(0), h(1), h(2)))


def test_config_allows_seven_players_and_checks_play_sizes() -> None:
    assert house_config(num_players=7).num_players == 7
    with pytest.raises(ValueError, match="less than or equal to 7"):
        HouseRules(num_players=8)
    with pytest.raises(ValueError, match="minimum exceeds maximum"):
        HouseRules(num_players=3, lead_min=3, lead_max=2)


# --- leading -----------------------------------------------------------------------------------


def test_leader_plays_two_to_four_cards_claiming_any_rank_and_cannot_pass() -> None:
    legal = legal_actions(start())
    assert all(isinstance(a, Play) for a in legal)
    assert {a.size for a in legal if isinstance(a, Play)} == {2, 3, 4}
    assert {a.claim for a in legal if isinstance(a, Play)} == set(range(R))


def test_leader_with_one_card_must_pass_and_the_lead_moves_on() -> None:
    hands = (h(0), h(0, 0, 1, 1, 1, 2, 2), h(0, 1, 2, 2, 3, 3, 3, 3))
    s = start(hands=hands)
    assert legal_actions(s) == [PASS]
    s = apply(s, PASS)
    assert s.current_player == 1
    assert s.round_rank is None


def test_single_card_lead_is_allowed_when_nobody_can_lead_two() -> None:
    hands = (h(0), h(1), h(2))
    discard = C.sub((4,) * R, h(0, 1, 2))
    s = new_game(SMALL3, hands, first_player=0, discard=discard)
    assert legal_actions(s) == [play(h(0), c) for c in range(R)]


# --- following ---------------------------------------------------------------------------------


def test_follower_can_call_add_one_to_four_of_the_round_rank_or_pass() -> None:
    s = apply(start(), play(h(0, 0), 0))
    legal = legal_actions(s)
    assert CHALLENGE in legal
    assert PASS in legal
    plays = [a for a in legal if isinstance(a, Play)]
    assert {a.claim for a in plays} == {0}
    assert {a.size for a in plays} == {1, 2, 3, 4}


def test_lie_called_bluffer_takes_the_pile_and_caller_leads() -> None:
    s = run(start(), play(h(1, 1), 0), CHALLENGE)  # seat 0 claims two aces, plays two 2s
    assert s.history[-2:] == (
        ChallengeEvent(1),
        RevealEvent(claimer=0, challenger=1, cards=h(1, 1), was_lie=True, taker=0),
    )
    assert s.hands[0] == HANDS[0]
    assert C.total(s.pile) == 0
    assert s.current_player == 1
    assert s.round_rank is None


def test_true_claim_called_caller_takes_the_pile_and_claimer_leads() -> None:
    s = run(start(), play(h(0, 0), 0), CHALLENGE)
    assert s.hands[1] == C.add(HANDS[1], h(0, 0))
    assert s.current_player == 0


def test_only_the_most_recent_play_is_called() -> None:
    s = run(start(), play(h(1, 1), 0), play(h(0), 0), CHALLENGE)  # seat 1 adds a true ace
    reveal = s.history[-1]
    assert isinstance(reveal, RevealEvent)
    assert reveal.claimer == 1
    assert not reveal.was_lie
    assert reveal.taker == 2
    assert s.hands[2] == C.add(HANDS[2], h(1, 1, 0))  # whole pile, both plays
    assert s.current_player == 1


def test_calling_right_passes_along_with_the_turn() -> None:
    s = run(start(), play(h(1, 1), 0), PASS)  # seat 1 lets it go
    assert s.current_player == 2
    assert CHALLENGE in legal_actions(s)
    s = apply(s, CHALLENGE)
    assert s.history[-1] == RevealEvent(0, 2, h(1, 1), True, 0)


def test_everyone_passes_then_last_player_may_add_or_pass_but_not_call() -> None:
    s = run(start(), play(h(0, 0), 0), PASS, PASS)
    assert s.current_player == 0
    legal = legal_actions(s)
    assert CHALLENGE not in legal
    assert PASS in legal
    assert {a.claim for a in legal if isinstance(a, Play)} == {0}
    added = apply(s, play(h(0), 0))
    assert added.current_player == 1
    assert added.history[-1] == PlayEvent(0, 1, 0)


def test_last_player_passing_too_sets_the_stack_aside_and_next_player_leads() -> None:
    s = run(start(), play(h(0, 0), 0), PASS, PASS, PASS)
    assert s.history[-1] == SetAsideEvent(count=2, next_leader=1)
    assert s.discard == h(0, 0)
    assert C.total(s.pile) == 0
    assert s.current_player == 1
    assert s.round_rank is None


# --- finishing ---------------------------------------------------------------------------------

FINISH_HANDS = (h(0, 0), h(0, 1, 1, 1, 2, 2, 3), h(0, 1, 2, 2, 3, 3, 3))


def test_last_cards_count_once_someone_adds_on_top() -> None:
    s = run(start(hands=FINISH_HANDS), play(h(0, 0), 0))
    assert C.total(s.hands[0]) == 0
    assert s.finished == ()  # still callable
    s = apply(s, play(h(0), 0))
    assert s.finished == (0,)
    assert FinishEvent(player=0, place=1) in s.history
    assert s.current_player == 2


def test_last_cards_count_once_everyone_passes() -> None:
    s = run(start(hands=FINISH_HANDS), play(h(0, 0), 0), PASS, PASS)
    assert s.finished == (0,)
    assert s.history[-2:] == (FinishEvent(0, 1), SetAsideEvent(2, 1))
    assert s.current_player == 1


def test_caught_on_the_last_cards_picks_up_and_plays_on() -> None:
    hands = (h(1, 1), h(0, 0, 1, 2, 2, 3, 3), h(0, 0, 1, 2, 2, 3, 3))
    s = run(start(hands=hands), play(h(1, 1), 0), CHALLENGE)
    assert s.finished == ()
    assert s.hands[0] == h(1, 1)
    assert s.current_player == 1


def test_true_last_cards_called_finish_and_the_lead_skips_the_finisher() -> None:
    s = run(start(hands=FINISH_HANDS), play(h(0, 0), 0), CHALLENGE)
    assert s.finished == (0,)
    assert s.hands[1] == C.add(FINISH_HANDS[1], h(0, 0))
    assert s.current_player == 1  # claimer won the call but is out: next active player leads


def test_finished_players_are_skipped_in_turn_order() -> None:
    s = run(start(hands=FINISH_HANDS), play(h(0, 0), 0), PASS, PASS)
    s = run(s, play(h(1, 1), 1), PASS)
    assert s.current_player == 1  # seat 2 passed; seat 0 is out, so seat 1 gets its extra chance


# --- end of game -------------------------------------------------------------------------------


def test_game_ends_when_one_player_is_left_and_places_score_evenly() -> None:
    hands = (h(0, 0), h(1, 1), h(0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3))
    s = run(start(hands=hands), play(h(0, 0), 0), PASS, PASS)  # seat 0 out first
    assert not s.is_terminal
    s = run(s, play(h(1, 1), 1), PASS)  # seat 1 plays out; seat 2 passes; it's confirmed
    assert s.finished == (0, 1)
    assert s.is_terminal
    assert legal_actions(s) == []
    assert s.returns() == (1.0, 0.0, -1.0)


def test_five_player_scores_are_evenly_spaced_and_sum_to_zero() -> None:
    from bluffnash.engine.house.state import place_scores

    assert place_scores(5) == (1.0, 0.5, 0.0, -0.5, -1.0)


def test_turn_cap_ranks_remaining_players_by_cards_left_sharing_ties() -> None:
    config = HouseRules(num_players=3, num_ranks=R, num_suits=4, max_turns=1)
    s = apply(new_game(config, HANDS, first_player=0), play(h(0, 0), 0))
    assert s.is_terminal
    # cards left: seat 0 has 3, seat 1 has 6, seat 2 has 5
    assert s.returns() == (1.0, -1.0, 0.0)
    tied = (h(0, 0, 0, 1, 1, 2), h(0, 1, 1, 2, 2), h(2, 3, 3, 3, 3))
    s = apply(new_game(config, tied, first_player=0), play(h(0, 0), 0))
    assert s.returns() == (1.0, -0.5, -0.5)  # seats 1 and 2 both hold 5: share 2nd and 3rd


def test_illegal_actions_are_rejected() -> None:
    s = start()
    assert not is_legal(s, CHALLENGE)  # nothing to call
    assert not is_legal(s, Pass())
    assert not is_legal(s, play(h(0), 0))  # a lead needs two cards
    with pytest.raises(IllegalActionError):
        apply(s, Challenge())
    s = apply(s, play(h(0, 0), 0))
    assert not is_legal(s, play(h(1), 1))  # wrong rank while following


def test_forced_label_only_when_a_leader_has_no_true_lead() -> None:
    from bluffnash.engine.house.labels import label_decision

    hands = (h(0, 1, 2, 3), h(0, 0, 1, 1, 2, 2), h(0, 1, 2, 3, 3, 3))
    s = start(hands=hands)
    lead = label_decision(s, play(h(0, 1), 0))
    assert lead.forced
    assert lead.is_lie
    assert lead.claim_was_lie is None  # nothing to call yet
    s = apply(s, play(h(0, 1), 0))
    follow = label_decision(s, PASS)
    assert follow.forced is None
    assert follow.claim_was_lie
    assert not follow.certain_lie  # seat 1 holds two aces: two more could still exist
    s2 = apply(start(hands=hands), play(h(2, 3), 3))  # claims two 4s
    proof = label_decision(apply(s2, PASS), PASS)  # seat 2 holds three 4s: impossible
    assert proof.certain_lie


def test_extra_chance_can_play_out_the_last_cards() -> None:
    hands = (h(0, 0, 0), h(0, 1, 1, 1, 2, 2, 3), h(1, 2, 2, 3, 3, 3))
    s = run(start(hands=hands), play(h(0, 0), 0), PASS, PASS, play(h(0), 0))
    assert C.total(s.hands[0]) == 0
    assert s.finished == ()
    assert s.current_player == 1
    assert CHALLENGE in legal_actions(s)


def test_a_true_call_on_the_last_cards_can_end_the_game() -> None:
    hands = (h(0, 0), h(1, 1), h(0, 0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3))
    s = run(start(hands=hands), play(h(0, 0), 0), PASS, PASS)
    s = run(s, play(h(1, 1), 1), CHALLENGE)
    assert s.finished == (0, 1)
    assert s.is_terminal
    assert s.hands[2] == C.add(hands[2], h(1, 1))
    assert s.returns() == (1.0, 0.0, -1.0)


def test_house_rules_have_their_own_fingerprint() -> None:
    from bluffnash.provenance import engine_fingerprint, house_fingerprint

    assert len(house_fingerprint()) == 16
    assert house_fingerprint() != engine_fingerprint()
