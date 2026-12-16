"""The recommender (D32): worlds drawn from the card-counting particles, rollouts that score each
move, and the Nash-Shark dial that blends the safe heuristic with the best-scoring move."""

from collections.abc import Iterator
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from bluffnash.advisor.belief import Belief, PlayModel, new_belief, update
from bluffnash.advisor.policies import ProfileBot, SafeBot
from bluffnash.advisor.recommend import (
    effective_weight,
    mixed,
    recommend,
    rollout,
    sample_worlds,
)
from bluffnash.advisor.tracker import Tracker, apply, new_tracker
from bluffnash.engine import cards as C
from bluffnash.engine.actions import Action, Challenge, Play
from bluffnash.engine.house.invariants import check_invariants
from bluffnash.engine.house.observation import observe
from bluffnash.engine.house.play import play_game, replay_states
from bluffnash.engine.house.rules import HouseRules, house_config
from bluffnash.engine.house.state import HouseState
from test_advisor_tracker_replay import entry_for

MODEL = PlayModel()


def snapshots(
    config: HouseRules, seed: int, me: int, particles: int = 200
) -> Iterator[tuple[Tracker, Belief, HouseState]]:
    """Replay a simulated game through the tracker and belief; yield after every move."""
    agents = [ProfileBot(MODEL)] * config.num_players
    result = play_game(config, agents, np.random.default_rng(seed))
    states = list(replay_states(result.log))
    rng = np.random.default_rng(seed + 1)
    tracker = new_tracker(config, me, result.log.first_player, states[0].hands[me])
    belief = new_belief(tracker, rng, particles, MODEL)
    yield tracker, belief, states[0]
    for before, after, action in zip(states, states[1:], result.log.actions, strict=False):
        entry = entry_for(tracker, before, after, action)
        nxt = apply(tracker, entry)
        belief = update(belief, tracker, entry, nxt, rng)
        tracker = nxt
        yield tracker, belief, after


# --- worlds ------------------------------------------------------------------------------------


@settings(max_examples=10, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.integers(3, 6), st.integers(0, 2**31), st.data())
def test_every_world_fits_what_you_know(players: int, seed: int, data: st.DataObject) -> None:
    config = house_config(players, max_turns=150)
    me = data.draw(st.integers(0, players - 1))
    rng = np.random.default_rng(seed)
    for tracker, belief, _ in snapshots(config, seed, me):
        mine = replace(tracker.observation(), hand_log=())
        for world in sample_worlds(belief, tracker, 4, rng):
            check_invariants(world)
            assert replace(observe(world, me), hand_log=()) == mine
            last = tracker.table.last
            if last is not None and last.player == me:
                assert world.last_cards == tracker.stack[-1].cards


# --- rollouts ----------------------------------------------------------------------------------


def test_a_rollout_ends_with_a_place_score_and_repeats_with_its_seed() -> None:
    config = house_config(4)
    tracker, belief, _ = next(snapshots(config, seed=5, me=1))
    world = sample_worlds(belief, tracker, 1, np.random.default_rng(0))[0]
    bots = [ProfileBot(MODEL)] * 4
    values = [
        rollout(world, 1, SafeBot(), bots, horizon=40, rng=np.random.default_rng(9))
        for _ in range(2)
    ]
    assert values[0] == values[1]
    assert -1.0 <= values[0] <= 1.0


# --- the dial ----------------------------------------------------------------------------------


def test_effective_weight_is_dial_times_confidence() -> None:
    assert effective_weight(0.5, 0.4) == pytest.approx(0.2)
    with pytest.raises(ValueError, match="dial"):
        effective_weight(1.5, 1.0)
    with pytest.raises(ValueError, match="confidence"):
        effective_weight(0.5, -0.1)


def test_mixing_moves_weight_from_the_safe_mix_to_the_best_move() -> None:
    a, b, c = Challenge(), Play((1, 0), 0), Play((0, 1), 0)
    nash: dict[Action, float] = {a: 0.8, b: 0.2}
    assert mixed(nash, best=c, weight=0.0) == nash
    assert mixed(nash, best=c, weight=1.0) == {c: 1.0}
    assert mixed(nash, best=b, weight=0.5) == pytest.approx({a: 0.4, b: 0.6})


# --- recommend ---------------------------------------------------------------------------------


def _my_turn(config: HouseRules, seed: int, me: int) -> tuple[Tracker, Belief]:
    for tracker, belief, _ in snapshots(config, seed, me):
        if tracker.table.current_player == me and tracker.table.turn > 3:
            return tracker, belief
    raise AssertionError("no turn of mine in this game")


def test_dial_at_nash_plays_the_safe_mix_and_risks_nothing() -> None:
    tracker, belief = _my_turn(house_config(4), seed=11, me=2)
    rec = recommend(tracker, belief, np.random.default_rng(0), dial=0.0, worlds=8, horizon=20)
    assert rec.weight == 0.0
    assert all(o.mix == pytest.approx(o.nash) for o in rec.options)
    assert rec.risk == pytest.approx(0.0)
    assert any(o.action == rec.pick and o.mix > 0 for o in rec.options)


def test_full_shark_with_full_confidence_plays_the_best_move() -> None:
    tracker, belief = _my_turn(house_config(4), seed=11, me=2)
    rec = recommend(
        tracker, belief, np.random.default_rng(0), dial=1.0, confidence=1.0, worlds=8, horizon=20
    )
    best = max(rec.options, key=lambda o: o.value)
    assert rec.best == best.action == rec.pick
    assert {o.action: o.mix for o in rec.options if o.mix > 0} == {best.action: 1.0}
    assert all(-1.0 <= o.value <= 1.0 for o in rec.options)
    assert rec.risk >= 0.0


def test_recommend_repeats_with_its_seed() -> None:
    tracker, belief = _my_turn(house_config(5), seed=3, me=0)
    runs = [
        recommend(tracker, belief, np.random.default_rng(4), dial=0.5, worlds=6, horizon=15)
        for _ in range(2)
    ]
    assert runs[0] == runs[1]


def test_recommend_refuses_when_it_is_not_your_turn() -> None:
    config = house_config(4)
    for tracker, belief, _ in snapshots(config, seed=2, me=0):
        if tracker.table.current_player != 0:
            with pytest.raises(ValueError, match="turn"):
                recommend(tracker, belief, np.random.default_rng(0))
            return


def test_it_goes_out_when_it_can_finish_with_a_true_play() -> None:
    config = HouseRules(num_players=3, num_ranks=3, num_suits=2, lead_min=1, lead_max=2)
    hand = C.from_ranks([0, 0], 3)
    tracker = new_tracker(config, me=0, first_player=0, hand=hand)
    belief = new_belief(tracker, np.random.default_rng(0), 50)
    rec = recommend(tracker, belief, np.random.default_rng(1), dial=1.0, worlds=16, horizon=30)
    assert rec.best == Play(hand, 0)
    assert max(o.value for o in rec.options) == pytest.approx(1.0)
