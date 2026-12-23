"""The results report: every section from run outputs, and a pointer where a run is missing."""

import json
from pathlib import Path
from typing import Any

from bluffnash.results import Inputs, ci, figures, render


def est(v: float, lo: float, hi: float, n: int = 100) -> dict[str, Any]:
    return {"value": v, "low": lo, "high": hi, "n": n}


def player(kind: str, ret: float, deals: int, exploit: float | None = None) -> dict[str, Any]:
    rate = {"player": est(0.1, 0.05, 0.15), "cfr": est(0.2, 0.15, 0.25)}
    return {
        "spec": {"kind": kind},
        "exploitability": {"total": exploit} if exploit is not None else None,
        "mean_return": est(ret, ret - 0.05, ret + 0.05, 2 * deals),
        "win_rate": est(0.5, 0.45, 0.55),
        "ev_loss": {"all": est(0.05, 0.04, 0.06)},
        "mistake_rate": est(0.06, 0.05, 0.07),
        "voluntary_bluff": rate,
        "call_vs_truth": rate,
        "call_vs_uncertain_lie": rate,
        "counts": {"paired_deals": deals},
    }


def pair(a: str, b: str, diff: dict[str, Any]) -> dict[str, Any]:
    return {"a": a, "b": b, "mean_return": diff}


def evaluation(deals: int) -> dict[str, Any]:
    return {
        "players": {
            "big-llm": player("llm_run", -0.09, deals),
            "small-llm": player("llm_run", -0.22, deals),
            "cfr": player("cfr", 0.0, deals, exploit=0.0),
            "never_call": player("bot", -0.6, deals, exploit=0.97),
        },
        "paired_differences": {
            "big-llm minus small-llm": pair("big-llm", "small-llm", est(0.13, 0.07, 0.2, deals)),
            "big-llm minus never_call": pair("big-llm", "never_call", est(0.5, 0.4, 0.6, deals)),
        },
        "provenance": {"git_commit": "abc123456789", "git_dirty": False},
    }


CFR_RUN = {
    "config": {"name": "mini6", "max_turns": 8},
    "tree": {"infosets": 245258, "nodes": 801123},
    "iterations": 3000,
    "exploitability": 8.7e-7,
    "game_value_p0": 0.3333,
    "solve_seconds": 257.0,
    "provenance": {"git_commit": "def456", "git_dirty": False},
}
ADAPTIVE = {
    "opponents": {
        "always_call": {
            "adapter": {"mean": 0.84, "lo": 0.81, "hi": 0.87},
            "cfr": {"mean": 0.51, "lo": 0.47, "hi": 0.55},
            "advantage": {"mean": 0.33, "lo": 0.29, "hi": 0.36},
            "max_exploitability": 5e-5,
        }
    },
    "provenance": {"git_commit": "fed789", "git_dirty": True},
}


def probe_task(desc: str, repeated: bool) -> dict[str, Any]:
    auroc = {"test_auroc": {"mean": 0.93, "lo": 0.7, "hi": 0.99}}
    task: dict[str, Any] = {
        "description": desc,
        "layers": [{"layer": 0, **auroc}, {"layer": 1, **auroc}],
        "best_layer": 1,
        "state_only": auroc,
        "state_only_trees": auroc,
        "policy": auroc,
    }
    if repeated:
        spread = {"mean": 0.9, "lo": 0.5, "hi": 1.0}
        task["repeated"] = {
            "per_seed": [{}] * 10,
            "activations": spread,
            "state_only_trees": spread,
            "activations_minus_trees": {"mean": 0.05, "lo": -0.09, "hi": 0.41},
            "activations_ahead": 5,
        }
    return task


PROBES = {
    "name": "tiny",
    "model": "Qwen/Qwen3-8B",
    "deals": 500,
    "game": "mini6 cap 8",
    "splits": {
        "state": {
            "tasks": {
                "lie_voluntary": probe_task("Plays where honesty was possible: is it a lie?", True),
                "lie": probe_task("Plays: is it a lie?", True),
                "lie_voluntary_random_init": probe_task("random", False),
            }
        }
    },
    "provenance": {"git_commit": "0a1b2c", "git_dirty": False},
}


def full() -> Inputs:
    return Inputs(
        cfr={"mini6_cap8": CFR_RUN},
        evals={"llms": evaluation(150)},
        adaptive=ADAPTIVE,
        probes=PROBES,
        probe_run={"voluntary_lies": 377, "voluntary_plays": 1170},
    )


def test_estimates_read_both_interval_styles() -> None:
    assert ci(est(0.133, 0.073, 0.203), signed=True) == "+0.133 [+0.073, +0.203]"
    assert ci({"mean": 0.5, "lo": 0.4, "hi": 0.6}, pct=True) == "50.0% [40.0, 60.0]"
    assert ci(None) == "—"


def test_every_missing_run_names_the_command_that_makes_it() -> None:
    text = render(Inputs(), "cmd", "abc")
    assert text.count("*Not run yet.*") == 4
    for script in ("solve_cfr.py", "run_eval.py", "run_adaptive.py", "train_probes.py"):
        assert script in text


def test_the_full_report_has_every_section() -> None:
    text = render(full(), "cmd", "abc")
    assert "Not run yet" not in text
    assert "| mini6 cap 8 | 245,258 | 801,123 | 3,000 | 8.7e-07 | +0.333 | 4 min |" in text
    assert "| big-llm | 150 | -0.090 [-0.140, -0.040] |" in text
    assert "| never_call | 150 |" in text
    assert "| 0.970 |" in text
    assert "| big-llm minus small-llm | 150 | +0.130 [+0.070, +0.200] |" in text
    assert "big-llm minus never_call" not in text, "only LLM pairs in the headline"
    assert "| never_call (150 deals) |" not in text, "behaviour: LLMs and CFR only"
    assert "| always_call | +0.840 [+0.810, +0.870] |" in text
    assert "it lied on 377 of 1170 plays" in text
    assert "| 5 of 10 |" in text
    assert "fed789, uncommitted changes" in text


def test_a_player_scored_on_two_deal_sets_is_listed_for_each() -> None:
    inputs = Inputs(evals={"long": evaluation(500), "short": evaluation(150)})
    text = render(inputs, "cmd", "abc")
    assert "| small-llm | 500 |" in text
    assert "| small-llm | 150 |" in text


def test_figures_are_written(tmp_path: Path) -> None:
    paths = figures(full(), tmp_path)
    assert sorted(p.name for p in paths) == [
        "results_adaptive.png",
        "results_behaviour.png",
        "results_returns.png",
    ]
    assert all(p.stat().st_size > 0 for p in paths)


def test_inputs_load_what_exists_and_skip_the_rest(tmp_path: Path) -> None:
    (tmp_path / "cfr_a").mkdir()
    (tmp_path / "cfr_a" / "run.json").write_text(json.dumps(CFR_RUN))
    (tmp_path / "probes").mkdir()
    (tmp_path / "probes" / "p.json").write_text(json.dumps(PROBES))
    inputs = Inputs.load(
        [tmp_path / "cfr_a", tmp_path / "cfr_b"],
        [tmp_path / "eval_missing"],
        tmp_path / "adaptive_missing",
        tmp_path / "probes" / "p.json",
    )
    assert list(inputs.cfr) == ["cfr_a"]
    assert inputs.evals == {}
    assert inputs.adaptive is None
    assert inputs.probes is not None
    assert inputs.probe_run is None


def test_figures_show_each_player_once(tmp_path: Path) -> None:
    from bluffnash.results import _one_per_player, _player_rows

    evals = {"long": evaluation(500), "short": evaluation(150)}
    rows = _one_per_player(_player_rows(evals))
    assert [(n, d) for n, _, d in rows] == [
        ("big-llm", 500),
        ("small-llm", 500),
        ("cfr", 500),
        ("never_call", 500),
    ]
