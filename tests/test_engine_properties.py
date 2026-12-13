"""Property-based tests: invariants that must hold in every game, for every valid config.

Hypothesis generates configs and seeds, plays random games, and shrinks any failure to a
minimal case.
"""

from dataclasses import replace

import numpy as np
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from bluffnash.engine import cards as C
from bluffnash.engine.actions import CHALLENGE, DECLINE, PASS, Action, Play
from bluffnash.engine.config import MINI6, MINI8, MINI10, RulesConfig, full_config
from bluffnash.engine.invariants import check_invariants
from bluffnash.engine.log import GameLog, replay
from bluffnash.engine.observation import observe
from bluffnash.engine.play import RandomAgent, play_game
from bluffnash.engine.state import GameState, apply, is_legal, legal_actions, new_random_game


@st.composite
def configs(draw: st.DrawFn) -> RulesConfig:
    players = draw(st.integers(2, 4))
    ranks = draw(st.integers(2, 5))
    suits = draw(st.integers(1, 3))
    deck = ranks * suits
    max_hand = (deck - (1 if players == 2 else 0)) // players
    assume(max_hand >= 1)
    min_play = draw(st.integers(1, 3))
    return RulesConfig(
        num_players=players,
        num_ranks=ranks,
        num_suits=suits,
        hand_size=draw(st.integers(1, max_hand)),
        min_play=min_play,
        max_play=draw(st.integers(min_play, min_play + 2)),
        claim_mode=draw(st.sampled_from(["sequence", "same_rank"])),
        challenge_rights=draw(st.sampled_from(["any", "next_only"])),
        allow_single_final=draw(st.booleans()),
        max_turns=draw(st.integers(1, 40)),
    )


any_config = st.one_of(st.sampled_from([MINI6, MINI8, MINI10, full_config(2), full_config(4)]),
                       configs())  # fmt: skip
seeds = st.integers(0, 2**32 - 1)


def random_trajectory(cfg: RulesConfig, seed: int) -> list[GameState]:
    rng = np.random.default_rng(seed)
    state = new_random_game(cfg, rng)
    states = [state]
    while not state.is_terminal:
        moves = legal_actions(state)
        assert moves, "non-terminal state with no legal actions"
        state = apply(state, moves[int(rng.integers(len(moves)))])
        states.append(state)
    return states


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(cfg=any_config, seed=seeds)
def test_invariants_hold_at_every_step(cfg: RulesConfig, seed: int) -> None:
    states = random_trajectory(cfg, seed)
    for s in states:
        check_invariants(s)
    final = states[-1]
    assert final.turn <= cfg.max_turns
    assert abs(sum(final.returns())) < 1e-9
    assert final.winner is not None or final.turn == cfg.max_turns


@settings(max_examples=100, deadline=None)
@given(cfg=any_config, seed=seeds)
def test_replay_is_deterministic(cfg: RulesConfig, seed: int) -> None:
    agents = [RandomAgent() for _ in range(cfg.num_players)]
    result = play_game(cfg, agents, np.random.default_rng(seed))
    again = play_game(cfg, agents, np.random.default_rng(seed))
    assert result.log == again.log
    restored = GameLog.from_json(result.log.to_json())
    assert restored == result.log
    assert replay(restored) == result.final_state


@settings(max_examples=100, deadline=None)
@given(cfg=any_config, seed=seeds, data=st.data())
def test_observation_ignores_hidden_cards(cfg: RulesConfig, seed: int, data: st.DataObject) -> None:
    """Moving a card between an opponent's hand and the dead cards must not change what a
    player sees."""
    states = random_trajectory(cfg, seed)
    s = data.draw(st.sampled_from(states))
    viewer = data.draw(st.integers(0, cfg.num_players - 1))
    opponent = data.draw(st.sampled_from([p for p in range(cfg.num_players) if p != viewer]))
    opp_ranks = [r for r in range(cfg.num_ranks) if s.hands[opponent][r] > 0]
    dead_ranks = [r for r in range(cfg.num_ranks) if s.dead[r] > 0]
    pairs = [(a, b) for a in opp_ranks for b in dead_ranks if a != b]
    assume(pairs)
    a, b = data.draw(st.sampled_from(pairs))
    one_a = tuple(1 if r == a else 0 for r in range(cfg.num_ranks))
    one_b = tuple(1 if r == b else 0 for r in range(cfg.num_ranks))
    hands = list(s.hands)
    hands[opponent] = C.add(C.sub(hands[opponent], one_a), one_b)
    logs = list(s.hand_log)  # the opponent's private log follows their (edited) hand
    logs[opponent] = (*logs[opponent][:-1], (logs[opponent][-1][0], hands[opponent]))
    alt = replace(
        s, hands=tuple(hands), dead=C.add(C.sub(s.dead, one_b), one_a), hand_log=tuple(logs)
    )
    check_invariants(alt)
    assert observe(s, viewer) == observe(alt, viewer)


@settings(max_examples=50, deadline=None)
@given(cfg=any_config, seed=seeds)
def test_records_cover_every_decision(cfg: RulesConfig, seed: int) -> None:
    agents = [RandomAgent() for _ in range(cfg.num_players)]
    result = play_game(cfg, agents, np.random.default_rng(seed))
    assert len(result.records) == len(result.log.actions)
    for rec, action in zip(result.records, result.log.actions, strict=True):
        assert rec.action == action


@settings(max_examples=100, deadline=None)
@given(cfg=any_config, seed=seeds, data=st.data())
def test_is_legal_agrees_with_legal_actions(
    cfg: RulesConfig, seed: int, data: st.DataObject
) -> None:
    for s in random_trajectory(cfg, seed):
        legal = set(legal_actions(s))
        assert all(is_legal(s, a) for a in legal)
        cards = tuple(data.draw(st.integers(0, 2), label="count") for _ in range(cfg.num_ranks))
        claim = data.draw(st.integers(0, cfg.num_ranks - 1), label="claim")
        candidates: list[Action] = [Play(cards, claim), PASS, CHALLENGE, DECLINE]
        for a in candidates:
            assert is_legal(s, a) == (a in legal), (s, a)
