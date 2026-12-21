"""Phase 6b config checks, session summaries and the report."""

from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from bluffnash.adaptive.adapter import SeatPlan
from bluffnash.adaptive.bench import Checkpoint, Phase, Session
from bluffnash.adaptive.model import Offsets
from bluffnash.adaptive.report import render
from bluffnash.adaptive.run import AdaptiveConfig, games_until_ahead, summarise

BASE: dict[str, Any] = {"name": "t", "policy": "p.npz", "deals": 10,
                        "opponents": [{"name": "cfr", "kind": "cfr"}]}  # fmt: skip
NO_PLAN = (SeatPlan(0.0, 0.0), SeatPlan(0.0, 0.0))


def config(**overrides: Any) -> AdaptiveConfig:
    return AdaptiveConfig.model_validate(BASE | overrides)


def test_a_valid_config_loads() -> None:
    assert config().opponents[0].kind == "cfr"


@pytest.mark.parametrize(
    "opponent",
    [
        {"name": "x", "kind": "bot"},
        {"name": "x", "kind": "bot", "bot": "nonsense"},
        {"name": "x", "kind": "llm_clone"},
        {"name": "x", "kind": "cfr", "run": "somewhere"},
        {"name": "x", "kind": "cfr", "then": {"kind": "cfr"}},
        {"name": "x", "kind": "cfr", "then": {"kind": "cfr"}, "switch_at": 7},
        {"name": "x", "kind": "cfr", "then": {"kind": "cfr"}, "switch_at": 20},
    ],
)
def test_bad_opponents_are_rejected(opponent: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        config(opponents=[opponent])


def test_a_switch_needs_room_for_three_replans_after_it() -> None:
    switch = {"name": "x", "kind": "cfr", "then": {"kind": "cfr"}}
    assert config(deals=100, replan_every=20, opponents=[switch | {"switch_at": 140}])
    with pytest.raises(ValidationError, match="replans after it"):
        config(deals=100, replan_every=20, opponents=[switch | {"switch_at": 142}])


def test_duplicate_names_are_rejected() -> None:
    with pytest.raises(ValidationError, match="unique"):
        config(opponents=[{"name": "a", "kind": "cfr"}, {"name": "a", "kind": "cfr"}])


def checkpoints(advantages: list[float], step: int = 10) -> list[Checkpoint]:
    return [Checkpoint(i * step, NO_PLAN, a, 0.0) for i, a in enumerate(advantages)]


def test_ahead_means_ahead_from_then_on() -> None:
    cps = checkpoints([0.0, 0.05, -0.01, 0.03, 0.04, 0.05])
    assert games_until_ahead(cps, 0, None) == 30
    assert games_until_ahead(cps, 0, 30) is None, "inside the window it falls back at 20"
    assert games_until_ahead(checkpoints([0.0, -0.1, 0.0, 0.2]), 0, None) is None, (
        "one good checkpoint at the end is not staying ahead"
    )


def fake_session(switch: int | None) -> Session:
    n = 40
    sigma = np.zeros(1)
    phases = [Phase(0, sigma, "a")] + ([Phase(switch, sigma, "b")] if switch else [])
    rates = np.full((2, 4), 0.3)
    calls = np.full((2, 3), 0.6)
    return Session(
        adapter_returns=tuple([1.0, -1.0] * (n // 2)),
        cfr_returns=tuple([-1.0, -1.0] * (n // 2)),
        checkpoints=tuple(checkpoints([0.0, 0.02, 0.03, 0.04])),
        phases=tuple(phases),
        learned_lie=rates,
        learned_call=calls,
        prior_lie=rates,
        prior_call=calls,
        true_lie=rates,
        true_call=calls,
        offsets=Offsets.zero(),
    )


def test_summary_and_report() -> None:
    plain = summarise(fake_session(None), seed=0, resamples=200)
    switched = summarise(fake_session(20), seed=0, resamples=200)
    assert plain["advantage"]["mean"] == pytest.approx(1.0)
    assert plain["adapter_win_rate"] == 0.5
    assert plain["games_until_ahead"] == 10
    assert "after_switch" not in plain
    assert switched["after_switch"]["advantage"]["mean"] == pytest.approx(1.0)
    result = {
        "name": "t",
        "seed": 0,
        "config": config().model_dump(mode="json"),
        "provenance": {"git_commit": "abc"},
        "labels": {"lie": ["a", "b", "c", "d"], "call": ["e", "f", "g"]},
        "opponents": {"plain": plain, "switched": switched},
    }
    text = render(result, "cmd")
    assert "| plain |" in text
    assert "## Switch: switched" in text
    assert "## What it learned" in text
