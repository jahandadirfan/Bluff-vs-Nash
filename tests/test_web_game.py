"""Glass Mind Bluff's game session (D33): you against characters and the Shark AI, with your own
AI (the Oracle) reasoning from your seat in plain view."""

from dataclasses import replace

import numpy as np
import pytest

from bluffnash.advisor.recommend import sample_worlds
from bluffnash.engine import cards as C
from bluffnash.engine.actions import PASS, Challenge, Play
from bluffnash.engine.house.state import legal_actions
from bluffnash.web.game import (
    ROSTER,
    GameError,
    GlassGame,
    act,
    new_glass_game,
    public_view,
    set_dial,
    xray,
)


def _play_out(game: GlassGame, seed: int) -> GlassGame:
    """You play random legal moves until the game ends."""
    rng = np.random.default_rng(seed)
    while not game.state.is_terminal:
        legal = legal_actions(game.state)
        game, _ = act(game, legal[int(rng.integers(len(legal)))])
    return game


def test_a_new_game_waits_for_you_with_advice() -> None:
    game, steps = new_glass_game(players=4, seed=1, dial=0.5)
    assert game.state.current_player == 0 or game.state.is_terminal
    assert all(s.seat != 0 for s in steps)  # only opponents moved before you
    view = public_view(game)
    assert [s.name for s in view.seats] == ["You", *[c.name for c in ROSTER[:3]]]
    assert view.advice is not None
    assert view.hand == list(game.state.hands[0])


def test_the_oracle_heat_map_is_exact_for_your_row_and_adds_up() -> None:
    game, _ = new_glass_game(players=5, seed=2, dial=0.0)
    view = public_view(game)
    assert view.heat[0] == [float(c) for c in game.state.hands[0]]
    for seat, row in enumerate(view.heat):
        assert sum(row) == pytest.approx(game.state.hand_sizes[seat], abs=0.01)


def test_your_screen_does_not_change_when_the_hidden_cards_do() -> None:
    game, _ = new_glass_game(players=4, seed=3, dial=0.5)
    rng = np.random.default_rng(0)
    for _ in range(4):
        legal = legal_actions(game.state)
        game, _ = act(game, legal[int(rng.integers(len(legal)))])
        if game.state.is_terminal:
            break
        view = public_view(game)
        for world in sample_worlds(game.you.belief, game.you.tracker, 3, rng):
            assert public_view(replace(game, state=world)) == view


def test_the_feed_shows_public_facts_only_until_a_call_reveals_cards() -> None:
    game, _ = new_glass_game(players=4, seed=4, dial=0.5)
    game = _play_out(game, seed=4)
    for step in game.feed:
        if step.kind == "play":
            assert step.count > 0
            assert step.revealed is None
        if step.kind == "call":
            assert step.revealed is not None
            assert step.lie is not None


def test_bot_claims_carry_the_oracles_bluff_chance() -> None:
    game, _ = new_glass_game(players=4, seed=5, dial=0.5)
    game = _play_out(game, seed=5)
    plays = [s for s in game.feed if s.kind == "play"]
    assert plays
    for s in plays:
        if s.seat == 0:
            assert s.p_lie is None
        else:
            assert s.p_lie is not None
            assert 0.0 <= s.p_lie <= 1.0


def test_illegal_or_out_of_turn_moves_are_refused() -> None:
    game, _ = new_glass_game(players=4, seed=6, dial=0.5)
    with pytest.raises(GameError, match="cards"):
        act(game, Play(C.from_ranks([0] * 4 + [1] * 4, 13), 0))  # you don't hold these
    if Challenge() not in legal_actions(game.state):
        with pytest.raises(GameError, match="call"):
            act(game, Challenge())
    game = _play_out(game, seed=6)
    with pytest.raises(GameError, match="over"):
        act(game, PASS)


def test_xray_reveals_every_play_only_at_the_end() -> None:
    game, _ = new_glass_game(players=4, seed=7, dial=1.0)
    with pytest.raises(GameError, match="end"):
        xray(game)
    game = _play_out(game, seed=7)
    report = xray(game)
    plays = [s for s in game.feed if s.kind == "play"]
    assert len(report.plays) == len(plays)
    for x in report.plays:
        assert sum(x.cards) == x.count
        assert x.lie == (x.cards[x.claim] != x.count)
    assert sum(s.lies for s in report.seats) == sum(x.lie for x in report.plays)
    assert len(report.places) == 4


def test_turning_the_dial_changes_the_mix_not_the_game() -> None:
    game, _ = new_glass_game(players=4, seed=8, dial=0.0)
    shark = set_dial(game, 1.0)
    assert shark.state == game.state
    assert shark.dial == 1.0
    assert shark.advice is not None
    assert shark.advice.weight == 1.0
    with pytest.raises(GameError, match="dial"):
        set_dial(game, 2.0)


def test_same_seed_same_game() -> None:
    a = _play_out(new_glass_game(players=5, seed=9, dial=0.5)[0], seed=1)
    b = _play_out(new_glass_game(players=5, seed=9, dial=0.5)[0], seed=1)
    assert a.feed == b.feed
