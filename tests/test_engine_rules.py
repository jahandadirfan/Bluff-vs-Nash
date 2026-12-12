"""Hand-written rule scenarios, one per rule and config switch.

Ranks are indexed from 0 (Ace). In mini8 the ranks are A, 2, 3, 4 with two of each.
"""

from dataclasses import replace

import pytest

from bluffnash.engine.actions import CHALLENGE, DECLINE, PASS, Play
from bluffnash.engine.config import MINI6, MINI8, MINI10, RulesConfig, get_config
from bluffnash.engine.events import RevealEvent, SetAsideEvent
from bluffnash.engine.state import (
    GameState,
    IllegalActionError,
    Phase,
    apply,
    legal_actions,
    new_game,
)

A, TWO, THREE, FOUR = 0, 1, 2, 3


def mini8_start() -> GameState:
    # p0: A A 2 | p1: 2 3 4 | dead: 3 4
    return new_game(MINI8, hands=((2, 1, 0, 0), (0, 1, 1, 1)), dead=(0, 0, 1, 1))


def play_all(state: GameState, *actions: object) -> GameState:
    for action in actions:
        state = apply(state, action)  # type: ignore[arg-type]
    return state


# --- setup -------------------------------------------------------------------------------------


def test_new_game_rejects_inconsistent_deal() -> None:
    with pytest.raises(ValueError, match="rank"):
        new_game(MINI8, hands=((2, 1, 0, 0), (0, 1, 1, 1)), dead=(0, 0, 2, 0))
    with pytest.raises(ValueError, match="hand"):
        new_game(MINI8, hands=((2, 2, 0, 0), (0, 0, 1, 1)), dead=(0, 0, 1, 1))


def test_new_game_initial_state() -> None:
    s = mini8_start()
    assert s.phase is Phase.PLAY
    assert s.current_player == 0
    assert s.required_rank == A
    assert s.turn == 0
    assert s.pile == (0, 0, 0, 0)


# --- sequence claims ---------------------------------------------------------------------------


def test_sequence_legal_plays_claim_required_rank_with_allowed_sizes() -> None:
    plays = legal_actions(mini8_start())
    assert set(plays) == {
        Play((1, 0, 0, 0), A),
        Play((0, 1, 0, 0), A),
        Play((2, 0, 0, 0), A),
        Play((1, 1, 0, 0), A),
    }


def test_play_opens_challenge_window_for_next_player() -> None:
    s = apply(mini8_start(), Play((2, 0, 0, 0), A))
    assert s.phase is Phase.CHALLENGE
    assert s.current_player == 1
    assert legal_actions(s) == [CHALLENGE, DECLINE]
    assert s.hands[0] == (0, 1, 0, 0)
    assert s.pile == (2, 0, 0, 0)


def test_declined_play_passes_turn_and_advances_rank() -> None:
    s = play_all(mini8_start(), Play((2, 0, 0, 0), A), DECLINE)
    assert s.phase is Phase.PLAY
    assert s.current_player == 1
    assert s.required_rank == TWO
    assert s.turn == 1
    assert s.pile == (2, 0, 0, 0)


def test_rank_sequence_wraps_from_last_rank_to_ace() -> None:
    s = replace(mini8_start(), required_rank=FOUR)
    s = play_all(s, Play((1, 0, 0, 0), FOUR), DECLINE)
    assert s.required_rank == A


def test_illegal_actions_are_rejected() -> None:
    s = mini8_start()
    with pytest.raises(IllegalActionError):
        apply(s, Play((1, 0, 0, 0), TWO))  # wrong claim rank
    with pytest.raises(IllegalActionError):
        apply(s, Play((0, 0, 1, 0), A))  # card not in hand
    with pytest.raises(IllegalActionError):
        apply(s, Play((2, 1, 0, 0), A))  # too many cards
    with pytest.raises(IllegalActionError):
        apply(s, CHALLENGE)  # no claim to challenge


# --- challenges --------------------------------------------------------------------------------


def test_caught_lie_claimer_takes_pile_and_player_after_claimer_moves() -> None:
    s = play_all(mini8_start(), Play((0, 1, 0, 0), A), CHALLENGE)
    assert s.hands[0] == (2, 1, 0, 0)
    assert s.pile == (0, 0, 0, 0)
    assert s.current_player == 1
    assert s.required_rank == TWO
    reveal = s.history[-1]
    assert isinstance(reveal, RevealEvent)
    assert reveal.was_lie
    assert reveal.taker == 0
    assert reveal.cards == (0, 1, 0, 0)


def test_failed_challenge_challenger_takes_pile() -> None:
    s = play_all(mini8_start(), Play((1, 0, 0, 0), A), CHALLENGE)
    assert s.hands[1] == (1, 1, 1, 1)
    assert s.hands[0] == (1, 1, 0, 0)
    assert s.current_player == 1


def test_partial_lie_counts_as_lie() -> None:
    assert Play((1, 1, 0, 0), A).is_lie
    assert not Play((2, 0, 0, 0), A).is_lie


# --- winning -----------------------------------------------------------------------------------


def last_card_state(p0_hand: tuple[int, ...], pile: tuple[int, ...]) -> GameState:
    return replace(mini8_start(), hands=(p0_hand, (0, 1, 1, 1)), pile=pile)


def test_last_cards_unchallenged_wins() -> None:
    s = play_all(last_card_state((1, 0, 0, 0), (1, 1, 0, 0)), Play((1, 0, 0, 0), A), DECLINE)
    assert s.phase is Phase.TERMINAL
    assert s.winner == 0
    assert s.returns() == (1.0, -1.0)


def test_last_cards_failed_challenge_wins() -> None:
    s = play_all(last_card_state((1, 0, 0, 0), (1, 1, 0, 0)), Play((1, 0, 0, 0), A), CHALLENGE)
    assert s.winner == 0
    assert s.hands[1] == (2, 2, 1, 1)


def test_last_cards_caught_lie_takes_pile_and_play_goes_on() -> None:
    s = play_all(last_card_state((0, 1, 0, 0), (2, 0, 0, 0)), Play((0, 1, 0, 0), A), CHALLENGE)
    assert s.phase is Phase.PLAY
    assert s.winner is None
    assert s.hands[0] == (2, 1, 0, 0)


# --- last card exception -----------------------------------------------------------------------


def single_card_state(cfg: RulesConfig) -> GameState:
    base = new_game(
        cfg, hands=((1, 1, 1, 1, 0), (1, 1, 0, 1, 1)), dead=(0, 0, 1, 0, 1)
    )  # mini10 deal; then move cards to the pile to reach a one-card hand
    return replace(base, hands=((1, 0, 0, 0, 0), (1, 2, 1, 1, 0)), pile=(0, 0, 0, 1, 1))


def test_single_final_on_allows_playing_last_card_alone() -> None:
    assert legal_actions(single_card_state(MINI10)) == [Play((1, 0, 0, 0, 0), A)]


def test_single_final_off_skips_stuck_player() -> None:
    cfg = get_config("mini10", allow_single_final=False)
    s = single_card_state(cfg)
    assert legal_actions(s) == [PASS]
    s = apply(s, PASS)
    assert s.current_player == 1
    assert s.required_rank == A  # a pass makes no claim, so the sequence doesn't advance
    assert s.turn == 1


# --- challenge rights (3 players) --------------------------------------------------------------


def three_player(**overrides: object) -> GameState:
    cfg = RulesConfig.model_validate(
        {"num_players": 3, "num_ranks": 3, "num_suits": 2, "hand_size": 2, "min_play": 1,
         "max_play": 2, **overrides}
    )  # fmt: skip
    return new_game(cfg, hands=((2, 0, 0), (0, 2, 0), (0, 0, 2)), dead=(0, 0, 0))


def test_any_rights_offer_challenge_to_each_opponent_in_turn_order() -> None:
    s = apply(three_player(), Play((1, 0, 0), A))
    assert s.current_player == 1
    s = apply(s, DECLINE)
    assert s.phase is Phase.CHALLENGE
    assert s.current_player == 2
    s = apply(s, DECLINE)
    assert s.phase is Phase.PLAY
    assert s.current_player == 1


def test_any_rights_later_opponent_can_challenge() -> None:
    s = play_all(three_player(), Play((1, 0, 0), A), DECLINE, CHALLENGE)
    assert s.hands[2] == (1, 0, 2)  # truthful claim: challenger takes the pile
    assert s.current_player == 1


def test_next_only_rights_close_window_after_next_player() -> None:
    s = play_all(three_player(challenge_rights="next_only"), Play((1, 0, 0), A), DECLINE)
    assert s.phase is Phase.PLAY
    assert s.current_player == 1


# --- same_rank claims --------------------------------------------------------------------------


def test_same_rank_leader_may_claim_any_rank() -> None:
    plays = legal_actions(three_player(claim_mode="same_rank"))
    assert PASS not in plays
    assert {a.claim for a in plays if isinstance(a, Play)} == {0, 1, 2}
    assert len(plays) == 2 * 3  # two card choices x three claimable ranks


def test_same_rank_followers_match_rank_or_pass_then_pile_set_aside() -> None:
    s = play_all(three_player(claim_mode="same_rank"), Play((1, 0, 0), THREE), DECLINE, DECLINE)
    follower_moves = legal_actions(s)
    assert PASS in follower_moves
    assert {a.claim for a in follower_moves if isinstance(a, Play)} == {THREE}
    s = play_all(s, PASS, PASS)
    assert isinstance(s.history[-1], SetAsideEvent)
    assert s.pile == (0, 0, 0)
    assert s.discard == (1, 0, 0)
    assert s.current_player == 0  # last player to play leads
    assert s.round_rank is None


def test_same_rank_challenge_winner_leads_next_round() -> None:
    s = play_all(three_player(claim_mode="same_rank"), Play((1, 0, 0), THREE), CHALLENGE)
    assert s.hands[0] == (2, 0, 0)  # lie caught
    assert s.current_player == 1  # challenger won, so leads
    assert s.round_rank is None


# --- turn cap and rewards ----------------------------------------------------------------------


def test_turn_cap_ends_game_in_draw() -> None:
    s = new_game(get_config("mini6", max_turns=1), hands=((1, 1, 0), (1, 0, 1)), dead=(0, 1, 1))
    s = play_all(s, Play((1, 0, 0), A), DECLINE)
    assert s.phase is Phase.TERMINAL
    assert s.winner is None
    assert s.returns() == (0.0, 0.0)
    assert legal_actions(s) == []


def test_rewards_are_zero_sum_with_many_players() -> None:
    s = replace(three_player(), winner=2, phase=Phase.TERMINAL)
    assert s.returns() == (-0.5, -0.5, 1.0)


def test_mini6_deal_is_valid() -> None:
    assert MINI6.dead_cards == 2
