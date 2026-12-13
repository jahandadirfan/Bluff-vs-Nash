"""Perfect recall through observations: a player's observation carries their own hand history, and
that is exactly enough to rebuild their information-state string (the key CFR policies use)."""

import itertools

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bluffnash.engine.actions import Play
from bluffnash.engine.config import MINI6, MINI8, get_config
from bluffnash.engine.infoset import information_state, information_state_from_observation
from bluffnash.engine.invariants import check_invariants
from bluffnash.engine.observation import observe
from bluffnash.engine.state import GameState, apply, legal_actions, new_game, new_random_game

CONFIGS = [
    MINI6,
    MINI8,
    get_config("mini8", claim_mode="same_rank"),
    get_config(
        "mini10", num_players=3, hand_size=3, claim_mode="same_rank", challenge_rights="next_only"
    ),
]


def random_playthrough(config_index: int, seed: int) -> list[GameState]:
    config = CONFIGS[config_index]
    rng = np.random.default_rng(seed)
    states = [new_random_game(config, rng)]
    while not states[-1].is_terminal:
        legal = legal_actions(states[-1])
        states.append(apply(states[-1], legal[int(rng.integers(len(legal)))]))
    return states


@settings(max_examples=60, deadline=None)
@given(st.integers(0, len(CONFIGS) - 1), st.integers(0, 2**32 - 1))
def test_observation_rebuilds_information_state(config_index: int, seed: int) -> None:
    states = random_playthrough(config_index, seed)
    for k in range(len(states)):
        for p in range(states[0].config.num_players):
            assert information_state_from_observation(observe(states[k], p)) == (
                information_state(states[: k + 1], p)
            )


@settings(max_examples=40, deadline=None)
@given(st.integers(0, len(CONFIGS) - 1), st.integers(0, 2**32 - 1))
def test_hand_log_tracks_every_hand_change(config_index: int, seed: int) -> None:
    states = random_playthrough(config_index, seed)
    for before, after in itertools.pairwise(states):
        check_invariants(after)
        for p, (old, new) in enumerate(zip(before.hands, after.hands, strict=True)):
            grew = len(after.hand_log[p]) - len(before.hand_log[p])
            assert grew == (old != new)
            if grew:
                assert after.hand_log[p][-1] == (len(after.history), new)


def test_hand_log_starts_with_the_dealt_hand() -> None:
    state = new_random_game(MINI8, np.random.default_rng(0))
    for p in range(2):
        assert state.hand_log[p] == ((0, state.hands[p]),)
        assert observe(state, p).hand_log == state.hand_log[p]


def test_observation_shows_only_own_hand_log() -> None:
    """Two deals that differ only in player 1's cards look identical to player 0."""
    a = new_game(MINI6, ((1, 1, 0), (1, 0, 1)), (0, 1, 1))
    b = new_game(MINI6, ((1, 1, 0), (0, 1, 1)), (1, 0, 1))
    assert observe(a, 0) == observe(b, 0)
    assert observe(a, 1) != observe(b, 1)
    play = Play(cards=(0, 1, 0), claim=0)  # play the 2, claiming an ace
    assert play in legal_actions(a)
    assert observe(apply(a, play), 0) == observe(apply(b, play), 0)


def test_rejects_observation_of_other_player() -> None:
    state = new_random_game(MINI6, np.random.default_rng(2))
    with pytest.raises(ValueError, match="out of range"):
        observe(state, 2)
