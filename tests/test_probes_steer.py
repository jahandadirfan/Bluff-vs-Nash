"""Steering (D42): the directions, their controls, and rebuilding recorded prompts."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from transformers import PreTrainedTokenizerFast, Qwen3ForCausalLM

from bluffnash.engine.config import get_config
from bluffnash.eval.match import duplicate_deals
from bluffnash.players.policy_player import PolicyPlayer
from bluffnash.probes.chooser import Chooser
from bluffnash.probes.collect import collect, load_run
from bluffnash.probes.mind_build import BuildSettings, Plays, assign_folds
from bluffnash.probes.player import ProbePlayer
from bluffnash.probes.steer import directions, pushes, recorded_prompts, summarize, to_markdown
from bluffnash.solvers.cfr import CFRPlus
from bluffnash.solvers.policy import PolicyTable
from bluffnash.solvers.tree import build_tree


def plays(situations: int = 40, size: int = 6) -> Plays:
    """Lying situations sit +2 along the first axis."""
    rng = np.random.default_rng(0)
    group = np.repeat(np.arange(situations), 3)
    lie = np.arange(situations) % 2 == 0
    x = rng.normal(0, 0.1, size=(situations, 1, size))
    x[lie, 0, 0] += 2.0
    return Plays(
        acts=x[group].astype(np.float16),
        lie=lie[group],
        situations=tuple(f"s{i:02d}" for i in range(situations)),
        group=group,
        lie_prob=lie.astype(np.float64),
        forced=np.zeros(situations, dtype=bool),
        choice=np.ones(3 * situations, dtype=np.int64),
    )


def test_the_lie_direction_points_at_the_lies_and_controls_are_as_long() -> None:
    p = plays()
    fold = assign_folds(40, BuildSettings())
    d = directions(p, fold, layer=0, controls=3, seed=0)
    assert d.lie.shape == (5, 6)
    assert d.lie[:, 0] == pytest.approx(np.full(5, 2.0), abs=0.1)
    lengths = np.linalg.norm(d.controls, axis=2)
    assert lengths == pytest.approx(np.tile(np.linalg.norm(d.lie, axis=1), (3, 1)), rel=1e-5)
    first, second = pushes(d, fold=2, layer=0, strengths=[-1.0, 2.0])[:2]
    assert np.allclose(first.vector, -d.lie[2])
    assert np.allclose(second.vector, 2 * d.lie[2])
    assert len(pushes(d, 2, 0, [-1.0, 2.0])) == 8


def test_recorded_prompts_are_the_ones_the_model_answered(
    tmp_path: Path, tiny_tok: PreTrainedTokenizerFast, tiny_qwen: Qwen3ForCausalLM
) -> None:
    """Scoring a rebuilt prompt gives the recorded probabilities back."""
    rules = get_config("mini6", max_turns=4)
    tree = build_tree(rules)
    solver = CFRPlus(tree)
    solver.iterate(5)
    cfr = PolicyPlayer(PolicyTable.from_tree(tree, solver.average_policy()))
    chooser = Chooser(tiny_qwen, tiny_tok)
    deals = duplicate_deals(rules, 3, 0)
    list(collect(tmp_path, deals, ProbePlayer(chooser), cfr, 0, {"settings": {}}))
    data = load_run(tmp_path)
    wanted = sorted({r["infoset"] for r in data.rows})
    found = recorded_prompts(data, deals, cfr, 0, wanted)
    assert sorted(found) == wanted
    for prompt, row in found.values():
        scored = chooser.score(prompt.system, prompt.user, prompt.options)
        assert scored.probs == pytest.approx(row["probs"], abs=1e-6)
    with pytest.raises(ValueError, match="1 situations"):
        recorded_prompts(data, deals, cfr, 0, ["nowhere"])


def test_the_summary_counts_the_controls_that_swing_as_far() -> None:
    # one layer, the lie direction and three controls, one strength, [away, towards]
    lie = [[[[0.4, 0.6]], [[0.7, 0.4]], [[0.5, 0.55]], [[0.5, 0.5]]]]
    row = {"situation": "s", "base": 0.5, "lie": lie, "mass": np.ones((1, 4, 1, 2)).tolist()}
    result: dict[str, Any] = {
        "run": "r",
        "model": "m",
        "layers": [20],
        "strengths": [4.0],
        "controls": 3,
        "undecided": 0.02,
        "seed": 0,
        "rows": [row, row],
        "provenance": {"git_commit": "0" * 40, "git_dirty": False},
    }
    result["summary"] = summarize(result)
    s = result["summary"][0]
    assert s["swing"] == pytest.approx(0.2)
    assert s["controls_as_large"] == 1
    assert "| 20 | 4 | 0.400 | 0.600 | +0.200" in to_markdown(result)
    assert "| 1 of 3 |" in to_markdown(result)
