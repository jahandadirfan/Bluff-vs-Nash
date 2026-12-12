"""Edge cases found in the Phase 1 review: same_rank rounds, seat wraparound, cap boundary, logs."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from bluffnash.engine.actions import CHALLENGE, DECLINE, PASS, Play
from bluffnash.engine.config import MINI8, MINI10, RulesConfig
from bluffnash.engine.events import SetAsideEvent
from bluffnash.engine.invariants import InvariantError, check_invariants
from bluffnash.engine.labels import label_decision
from bluffnash.engine.log import read_jsonl, replay, write_jsonl
from bluffnash.engine.observation import observe
from bluffnash.engine.play import RandomAgent, play_game
from bluffnash.engine.state import GameState, Phase, apply, legal_actions, new_game

A = 0


def run(state: GameState, *actions: object) -> GameState:
    for action in actions:
        state = apply(state, action)  # type: ignore[arg-type]
    return state


def cfg(players: int, **overrides: object) -> RulesConfig:
    base = {"num_players": players, "num_ranks": players if players > 2 else 3, "num_suits": 2,
            "hand_size": 2, "min_play": 1, "max_play": 2}  # fmt: skip
    return RulesConfig.model_validate(base | overrides)


def three(**overrides: object) -> GameState:
    return new_game(cfg(3, **overrides), hands=((2, 0, 0), (0, 2, 0), (0, 0, 2)), dead=(0, 0, 0))


# --- same_rank rounds ----------------------------------------------------------------------------


def test_same_rank_follower_who_played_last_leads_after_set_aside() -> None:
    s = run(three(claim_mode="same_rank"), Play((1, 0, 0), 2), DECLINE, DECLINE)
    s = run(s, Play((0, 1, 0), 2), DECLINE, DECLINE)  # p1 follows
    assert s.passes_in_row == 0
    s = run(s, PASS, PASS)  # p2, p0
    assert isinstance(s.history[-1], SetAsideEvent)
    assert s.current_player == 1
    assert s.discard == (1, 1, 0)


def test_same_rank_play_resets_pass_count() -> None:
    s = run(three(claim_mode="same_rank"), Play((1, 0, 0), 2), DECLINE, DECLINE)
    s = run(s, PASS)  # p1 passes
    assert s.passes_in_row == 1
    s = run(s, Play((0, 0, 1), 2), DECLINE, DECLINE)  # p2 plays: count resets
    assert s.passes_in_row == 0
    s = run(s, PASS, PASS)  # p0, p1
    assert s.current_player == 2
    assert s.round_rank is None


def test_same_rank_two_players_one_pass_sets_pile_aside() -> None:
    c = cfg(2, claim_mode="same_rank")
    s = new_game(c, hands=((1, 1, 0), (1, 0, 1)), dead=(0, 1, 1))
    s = run(s, Play((1, 0, 0), 1), DECLINE, PASS)
    assert isinstance(s.history[-1], SetAsideEvent)
    assert s.current_player == 0


def test_same_rank_true_claim_challenged_claimer_leads() -> None:
    s = run(three(claim_mode="same_rank"), Play((1, 0, 0), A), CHALLENGE)
    assert s.hands[1] == (1, 2, 0)
    assert s.current_player == 0
    assert s.round_rank is None


def test_same_rank_stuck_players_can_only_pass() -> None:
    base = three(claim_mode="same_rank", min_play=2, max_play=2, allow_single_final=False)
    follower = replace(base, hands=((2, 0, 0), (0, 1, 0), (0, 0, 2)), pile=(0, 1, 0),
                       round_rank=2, round_last_player=0, current_player=1)  # fmt: skip
    assert legal_actions(follower) == [PASS]
    leader = replace(follower, round_rank=None, round_last_player=None)
    assert legal_actions(leader) == [PASS]
    after = apply(leader, PASS)
    assert after.current_player == 2
    assert after.round_rank is None
    assert after.passes_in_row == 0


# --- seat wraparound ----------------------------------------------------------------------------


def four_player_claim_by_seat_2(**overrides: object) -> GameState:
    hands = ((2, 0, 0, 0), (0, 2, 0, 0), (0, 0, 2, 0), (0, 0, 0, 2))
    s = new_game(cfg(4, **overrides), hands=hands, dead=(0, 0, 0, 0))
    return apply(replace(s, current_player=2, required_rank=2), Play((0, 0, 1, 0), 2))


def test_challenge_window_wraps_around_the_table() -> None:
    s = four_player_claim_by_seat_2()
    order = []
    while s.phase is Phase.CHALLENGE:
        order.append(s.current_player)
        s = apply(s, DECLINE)
    assert order == [3, 0, 1]
    assert s.current_player == 3


def test_next_only_with_nonzero_claimer() -> None:
    s = apply(four_player_claim_by_seat_2(challenge_rights="next_only"), DECLINE)
    assert s.phase is Phase.PLAY
    assert s.current_player == 3


# --- winning --------------------------------------------------------------------------------------


def last_turn(p0_hand: tuple[int, ...], pile: tuple[int, ...]) -> GameState:
    s = new_game(MINI8, hands=((2, 1, 0, 0), (0, 1, 1, 1)), dead=(0, 0, 1, 1))
    return replace(s, hands=(p0_hand, (0, 1, 1, 1)), pile=pile, turn=MINI8.max_turns - 1)


@pytest.mark.parametrize("response", [DECLINE, CHALLENGE])
def test_win_on_final_turn_beats_draw(response: object) -> None:
    s = run(last_turn((1, 0, 0, 0), (1, 1, 0, 0)), Play((1, 0, 0, 0), A), response)
    assert s.is_terminal
    assert s.winner == 0
    assert s.returns() == (1.0, -1.0)


def test_caught_lie_on_final_turn_is_draw() -> None:
    s = run(last_turn((0, 1, 0, 0), (2, 0, 0, 0)), Play((0, 1, 0, 0), A), CHALLENGE)
    assert s.is_terminal
    assert s.winner is None


def test_single_final_card_wins() -> None:
    base = new_game(MINI10, hands=((1, 1, 1, 1, 0), (1, 1, 0, 1, 1)), dead=(0, 0, 1, 0, 1))
    s = replace(base, hands=((1, 0, 0, 0, 0), (1, 2, 1, 1, 0)), pile=(0, 0, 0, 1, 1))
    s = run(s, Play((1, 0, 0, 0, 0), A), DECLINE)
    assert s.winner == 0


# --- labels ---------------------------------------------------------------------------------------


def test_certain_lie_boundary_and_partial_lie_claim() -> None:
    s = new_game(MINI8, hands=((1, 1, 1, 0), (1, 1, 0, 1)), dead=(0, 0, 1, 1))
    s = apply(s, Play((1, 1, 0, 0), A))  # partial lie: an A and a 2 claimed as two Aces
    rec = label_decision(s, DECLINE)
    assert rec.claim_was_lie is True
    assert rec.certain_lie is True  # p1's Ace + 2 claimed > 2 Aces in the deck
    s1 = apply(new_game(MINI8, hands=((1, 1, 1, 0), (1, 1, 0, 1)), dead=(0, 0, 1, 1)),
               Play((1, 0, 0, 0), A))  # fmt: skip
    assert label_decision(s1, DECLINE).certain_lie is False  # 1 + 1 == 2: possible


def test_label_with_precomputed_legal_matches() -> None:
    s = new_game(MINI8, hands=((0, 1, 1, 1), (2, 1, 0, 0)), dead=(0, 0, 1, 1))
    play = Play((0, 1, 0, 0), A)
    assert label_decision(s, play) == label_decision(s, play, legal_actions(s))


# --- observation, runner, logs --------------------------------------------------------------------


def test_observe_rejects_out_of_range_player() -> None:
    s = new_game(MINI8, hands=((2, 1, 0, 0), (0, 1, 1, 1)), dead=(0, 0, 1, 1))
    with pytest.raises(ValueError, match="out of range"):
        observe(s, -1)
    with pytest.raises(ValueError, match="out of range"):
        observe(s, 2)


def test_play_game_rejects_mid_game_initial_state() -> None:
    s = new_game(MINI8, hands=((2, 1, 0, 0), (0, 1, 1, 1)), dead=(0, 0, 1, 1))
    mid = apply(s, Play((1, 0, 0, 0), A))
    with pytest.raises(ValueError, match="fresh deal"):
        play_game(
            MINI8, [RandomAgent(), RandomAgent()], np.random.default_rng(0), initial_state=mid
        )


def test_jsonl_roundtrip_with_nonzero_first_player(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    start = new_game(MINI8, hands=((2, 1, 0, 0), (0, 1, 1, 1)), dead=(0, 0, 1, 1), first_player=1)
    agents = [RandomAgent(), RandomAgent()]
    results = [play_game(MINI8, agents, rng, initial_state=start) for _ in range(5)]
    path = tmp_path / "games.jsonl"
    write_jsonl(path, (r.log for r in results))
    logs = list(read_jsonl(path))
    assert [log.first_player for log in logs] == [1] * 5
    assert [replay(log) for log in logs] == [r.final_state for r in results]


# --- the invariant checker itself can fail -------------------------------------------------------


def test_invariant_checker_detects_broken_states() -> None:
    s = new_game(MINI8, hands=((2, 1, 0, 0), (0, 1, 1, 1)), dead=(0, 0, 1, 1))
    check_invariants(s)
    broken = [
        replace(s, pile=(1, 0, 0, 0)),  # card created
        replace(s, hands=((2, 1, 0, 0), (0, 1, 1, 0)), dead=(0, 0, 1, 2)),  # dead count changed
        replace(s, phase=Phase.CHALLENGE),  # challenge phase without a claim
        replace(s, winner=0, phase=Phase.TERMINAL),  # winner holding cards
        replace(s, phase=Phase.TERMINAL),  # terminal with no winner before the cap
        replace(s, turn=MINI8.max_turns + 1),
        replace(s, round_rank=1),  # same_rank field in sequence mode
    ]
    for state in broken:
        with pytest.raises(InvariantError):
            check_invariants(state)
