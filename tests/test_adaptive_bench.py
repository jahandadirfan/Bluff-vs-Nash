"""The adaptive exploiter end to end: it must gain against leaky opponents and stay safe."""

from dataclasses import replace

import numpy as np
import pytest

from bluffnash.adaptive.adapter import AdapterSettings
from bluffnash.adaptive.bench import Phase, Session, expected_return, run_session
from bluffnash.adaptive.model import ModelSettings
from bluffnash.engine.config import get_config
from bluffnash.eval.exploit import measure_policy
from bluffnash.eval.match import duplicate_deals
from bluffnash.eval.strategies import BOTS
from bluffnash.solvers.cfr import CFRPlus
from bluffnash.solvers.tree import F64, GameTree, build_tree

SMALL = get_config("mini6", max_turns=4)
FAST = AdapterSettings(
    model=ModelSettings(decay=0.995),
    half_confidence=30.0,
    max_exploitability=0.05,
    first_iterations=150,
    warm_iterations=40,
)


@pytest.fixture(scope="module")
def tree() -> GameTree:
    return build_tree(SMALL)


@pytest.fixture(scope="module")
def nash(tree: GameTree) -> F64:
    solver = CFRPlus(tree)
    solver.iterate(300)
    return solver.average_policy()


def session(
    tree: GameTree,
    nash: F64,
    phases: list[Phase],
    deals: int = 100,
    settings: AdapterSettings = FAST,
) -> Session:
    deal_list = duplicate_deals(SMALL, deals, seed=1)
    return run_session(tree, nash, phases, deal_list, settings, replan_every=50, seed=2)


def bot(tree: GameTree, name: str) -> F64:
    return measure_policy(tree, BOTS[name]).sigma


def test_it_learns_to_beat_a_player_who_always_calls(tree: GameTree, nash: F64) -> None:
    s = session(tree, nash, [Phase(0, bot(tree, "always_call"), "always_call")])
    assert s.checkpoints[0].advantage == pytest.approx(0.0, abs=1e-9), "it starts as CFR"
    assert s.checkpoints[-1].advantage > 0.05
    assert all(c.exploitability <= FAST.max_exploitability + 1e-9 for c in s.checkpoints)
    assert s.learned_call.min() > 0.85


def test_against_a_player_who_never_calls_it_pulls_ahead_with_enough_games(
    tree: GameTree, nash: F64
) -> None:
    """Slower: CFR's own equilibrium already beats this bot well in seat 0, and a half-learned
    model costs a little at first (see D37)."""
    s = session(tree, nash, [Phase(0, bot(tree, "never_call"), "never_call")], deals=400)
    assert s.checkpoints[-1].advantage > 0.02
    assert s.learned_call.max() < 0.5


def test_against_the_equilibrium_it_does_not_lose(tree: GameTree, nash: F64) -> None:
    s = session(tree, nash, [Phase(0, nash, "cfr")], deals=60)
    assert np.allclose(s.true_lie, s.prior_lie, equal_nan=True)
    assert all(abs(c.advantage) < 0.02 for c in s.checkpoints)


def test_a_switch_is_followed(tree: GameTree, nash: F64) -> None:
    phases = [Phase(0, bot(tree, "never_call"), "never_call"),
              Phase(100, bot(tree, "always_call"), "always_call")]  # fmt: skip
    forgetful = replace(FAST, model=ModelSettings(decay=0.95))
    s = session(tree, nash, phases, settings=forgetful)
    after = [c for c in s.checkpoints if c.games > 100]
    assert after[-1].advantage > 0.0
    assert s.learned_call.min() > 0.5, "recent evidence says it now calls"
    assert np.nanmin(s.true_call) > 0.5, "the true rates are the opponent's after the switch"


def test_exact_expected_return_of_the_equilibrium_against_itself_is_zero(
    tree: GameTree, nash: F64
) -> None:
    assert expected_return(tree, nash, nash) == pytest.approx(0.0, abs=1e-9)


def test_played_games_are_paired(tree: GameTree, nash: F64) -> None:
    s = session(tree, nash, [Phase(0, nash, "cfr")], deals=10)
    assert len(s.adapter_returns) == len(s.cfr_returns) == 20
    assert np.isin(s.adapter_returns, (-1.0, 0.0, 1.0)).all()


def test_bad_phase_schedules_are_rejected(tree: GameTree, nash: F64) -> None:
    with pytest.raises(ValueError, match="game 0"):
        session(tree, nash, [Phase(5, nash, "cfr")], deals=2)
