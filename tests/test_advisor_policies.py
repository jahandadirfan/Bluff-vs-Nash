"""The rollout players and the move list the recommender scores (D32)."""

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from bluffnash.advisor.belief import PlayModel
from bluffnash.advisor.policies import (
    SAFE_BLUFF_RATE,
    ProfileBot,
    SafeBot,
    candidates,
    junk,
    safe_mix,
    table_of,
)
from bluffnash.engine import cards as C
from bluffnash.engine.actions import PASS, Challenge, Play
from bluffnash.engine.house import table as T
from bluffnash.engine.house.observation import observe
from bluffnash.engine.house.play import play_game
from bluffnash.engine.house.rules import HouseRules, house_config
from bluffnash.engine.house.state import apply, is_legal, legal_actions, new_random_game

CFG = HouseRules(num_players=3, num_ranks=4, num_suits=4, max_turns=400)


def _hand(*ranks: int) -> C.Counts:
    return C.from_ranks(list(ranks), CFG.num_ranks)


def _following(claim: int = 0, count: int = 2) -> T.Table:
    """Seat 1 to act on seat 0's play of ``count`` cards claiming ``claim``."""
    t = T.new_table(CFG, (6, 5, 5), first_player=0)
    t = T.apply_play(t, count, claim)
    return t


# --- the rollout players -----------------------------------------------------------------------


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.integers(2, 6), st.integers(0, 2**32 - 1))
def test_rollout_players_only_make_legal_moves(players: int, seed: int) -> None:
    config = house_config(players, max_turns=400)
    agents = [SafeBot() if p % 2 else ProfileBot(PlayModel()) for p in range(players)]
    result = play_game(config, agents, np.random.default_rng(seed))  # raises on illegal moves
    assert result.final_state.is_terminal


def test_table_of_rebuilds_the_public_table() -> None:
    rng = np.random.default_rng(3)
    state = new_random_game(house_config(4), rng)
    for _ in range(6):
        state = apply(state, legal_actions(state)[-1])
        for seat in range(4):
            assert table_of(observe(state, seat)) == state.table


def test_a_never_bluffing_profile_plays_true_cards_or_passes() -> None:
    honest = ProfileBot(PlayModel(stuck_bluff=0.0, able_bluff=0.0, able_pass=0.0), call_rate=0.0)
    t = _following(claim=1)
    rng = np.random.default_rng(0)
    for _ in range(50):
        action = honest.decide(_hand(1, 1, 2, 3, 3), t, rng)
        assert action == PASS or (isinstance(action, Play) and action.cards[1] == action.size)
        assert honest.decide(_hand(0, 2, 3, 3, 3), t, rng) == PASS


# --- the move list -----------------------------------------------------------------------------


def test_junk_dumps_the_loneliest_cards_first() -> None:
    assert junk(_hand(0, 1, 1, 2, 2, 2, 3), avoid=3, k=2) == _hand(0, 1)


def test_following_moves_include_call_pass_honest_and_one_bluff_per_size() -> None:
    t = _following(claim=1)
    moves = candidates(_hand(1, 2, 3, 3), t)
    assert Challenge() in moves
    assert PASS in moves
    assert Play(_hand(1), 1) in moves  # honest single
    assert Play(_hand(1, 2), 1) in moves  # one true card plus the loneliest junk
    assert all(isinstance(m, Play) and m.claim == 1 for m in moves if isinstance(m, Play))
    assert len(moves) == len(set(moves))


def test_leading_moves_cover_every_honest_lead_and_bluff_on_the_best_rank() -> None:
    t = T.new_table(CFG, (6, 5, 5), first_player=0)
    moves = candidates(_hand(0, 0, 0, 2, 2, 3), t)
    honest = {m for m in moves if isinstance(m, Play) and m.cards[m.claim] == m.size}
    assert honest == {Play(_hand(0, 0), 0), Play(_hand(0, 0, 0), 0), Play(_hand(2, 2), 2)}
    assert Play(_hand(0, 0, 0, 3), 0) in moves  # stretch the best rank with a lone card
    assert Challenge() not in moves
    assert PASS not in moves


@settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.integers(2, 6), st.integers(0, 2**32 - 1))
def test_every_candidate_is_legal_along_real_games(players: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    state = new_random_game(house_config(players, max_turns=200), rng)
    while not state.is_terminal:
        hand = state.hands[state.current_player]
        moves = candidates(hand, state.table)
        assert moves
        assert all(is_legal(state, m) for m in moves)
        state = apply(state, SafeBot().decide(hand, state.table, rng))


# --- the safe (Nash-end) heuristic ----------------------------------------------------------------


def test_safe_mix_calls_near_certain_lies() -> None:
    assert safe_mix(_hand(2, 3), _following(claim=1), p_lie=0.95) == {Challenge(): 1.0}


def test_safe_mix_follows_honestly_with_every_copy() -> None:
    mix = safe_mix(_hand(1, 1, 2), _following(claim=1), p_lie=0.3)
    assert mix == {Play(_hand(1, 1), 1): 1.0}


def test_safe_mix_bluffs_small_at_a_fixed_rate_when_stuck() -> None:
    mix = safe_mix(_hand(0, 2, 3, 3), _following(claim=1), p_lie=0.3)
    assert mix == pytest.approx({Play(_hand(0), 1): SAFE_BLUFF_RATE, PASS: 1 - SAFE_BLUFF_RATE})


def test_safe_mix_leads_its_biggest_honest_set() -> None:
    t = T.new_table(CFG, (6, 5, 5), first_player=0)
    assert safe_mix(_hand(0, 2, 2, 2, 3, 3), t, p_lie=None) == {Play(_hand(2, 2, 2), 2): 1.0}


def test_safe_mix_moves_are_candidates() -> None:
    for hand, t, p in [
        (_hand(0, 2, 3, 3), _following(claim=1), 0.3),
        (_hand(1, 1, 2), _following(claim=1), 0.3),
        (_hand(0, 1, 2, 3), T.new_table(CFG, (6, 5, 5), first_player=0), None),
    ]:
        mix = safe_mix(hand, t, p)
        assert sum(mix.values()) == pytest.approx(1.0)
        assert set(mix) <= set(candidates(hand, t))
