"""Probe training: tasks, deal-level splits, per-layer AUROC, and the state-only baseline."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from bluffnash.probes.collect import Dataset
from bluffnash.probes.features import current_hand, state_features
from bluffnash.probes.report import plot, render
from bluffnash.probes.train import (
    TASKS,
    ProbeSettings,
    lie_probability,
    repeated_splits,
    shuffled_control,
    split_groups,
    train_task,
    transfer,
)


@pytest.mark.parametrize(
    ("infoset", "hand"),
    [
        ("p0:22", (0, 2, 0)),
        ("p0:22 0P2A [-] 1C R22L>0 [22] 1P12", (0, 2, 0)),
        ("p1:33 0P1A 1D 1P12 [3] 0C R3L>1 [233] 0P13", (0, 1, 2)),
        ("p0:A2 0P2A [-]", (0, 0, 0)),
    ],
)
def test_the_current_hand_is_the_last_one_recorded(infoset: str, hand: tuple[int, ...]) -> None:
    assert current_hand(infoset, num_ranks=3) == hand


def row(deal: int, seat: int, lie: bool, forced: bool, hand: str = "22") -> dict[str, Any]:
    return {
        "deal": deal,
        "seat": seat,
        "phase": "play",
        "infoset": f"p{seat}:{hand}",
        "pile_size": 0,
        "hand_sizes": [2, 2],
        "claim": 0,
        "turn": 0,
        "is_lie": lie,
        "forced": forced,
        "legal": [{"type": "play", "cards": [0, 1, 0], "claim": 0}],
    }


HONEST = {"type": "play", "cards": [0, 1, 0], "claim": 1}
LIE = {"type": "play", "cards": [1, 0, 0], "claim": 1}


def synthetic(n_deals: int, seed: int, signal: float, situations: int = 60) -> Dataset:
    """Two layers: layer 1 carries the lie label with strength ``signal``, layer 0 is noise.
    Decisions come from ``situations`` distinct information states, as in a small game."""
    rng = np.random.default_rng(seed)
    rows, acts = [], []
    for d in range(n_deals):
        for s in (0, 1):
            for _ in range(3):
                lie = bool(rng.random() < 0.4)
                q = float(np.clip(0.4 + 0.3 * (1 if lie else -1) + rng.normal(0, 0.2), 0, 1))
                situation = int(rng.integers(situations))
                r = row(d, s, lie, forced=bool(rng.random() < 0.3))
                r |= {
                    "infoset": f"p{s}:22 x{situation}",
                    "legal": [HONEST, LIE],
                    "probs": [1 - q, q],
                    "choice": 1 + lie,
                }
                rows.append(r)
                x = rng.normal(size=(2, 8))
                x[1, 0] += signal * (1.0 if lie else -1.0)
                acts.append(x)
    game = np.array([2 * r["deal"] + r["seat"] for r in rows])
    return Dataset(rows, np.array(acts, dtype=np.float16), game)


def test_splits_keep_both_seats_of_a_deal_together() -> None:
    deals = np.repeat(np.arange(50), 4)
    split = split_groups(deals, seed=0)
    for part in ("train", "val", "test"):
        assert split[part].any()
    for d in range(50):
        parts = {p for p in ("train", "val", "test") if split[p][deals == d].any()}
        assert len(parts) == 1
    assert sum(split[p].sum() for p in ("train", "val", "test")) == len(deals)


def test_a_planted_signal_is_found_in_its_layer_only() -> None:
    data = synthetic(120, seed=1, signal=1.5)
    result = train_task(data, TASKS["lie"], features=None, settings=ProbeSettings(resamples=50))
    auroc = [layer["test_auroc"]["mean"] for layer in result["layers"]]
    assert auroc[1] > 0.85
    assert abs(auroc[0] - 0.5) < 0.12


def test_the_voluntary_task_drops_forced_plays() -> None:
    data = synthetic(30, seed=3, signal=1.0)
    keep, y = TASKS["lie_voluntary"].select(data.rows)
    assert not any(data.rows[i]["forced"] for i in np.nonzero(keep)[0])
    assert len(y) == keep.sum()


def test_state_features_have_one_row_per_decision() -> None:
    rows = [row(0, 0, True, True), row(0, 1, False, False, hand="A2")]
    x = state_features(rows, num_ranks=3)
    assert x.shape[0] == 2
    assert not np.array_equal(x[0], x[1])


def test_state_features_accept_rows_that_are_not_plays() -> None:
    call = row(0, 0, True, True) | {"phase": "challenge", "forced": None, "is_lie": None}
    no_claim = row(0, 1, False, False) | {"phase": "pass", "claim": None, "forced": None}
    assert np.isfinite(state_features([call, no_claim], num_ranks=3)).all()


def test_the_report_has_every_probe_and_control(tmp_path: Path) -> None:
    data = synthetic(80, seed=4, signal=1.5)
    features = state_features(data.rows, num_ranks=3)
    splits = {}
    for split in ("deal", "state"):
        settings = ProbeSettings(resamples=20, split=split)
        voluntary = train_task(data, TASKS["lie_voluntary"], features, settings)
        voluntary["shuffled"] = shuffled_control(data, TASKS["lie_voluntary"], 1, settings, 3)
        if split == "state":
            voluntary["repeated"] = repeated_splits(
                data, TASKS["lie_voluntary"], features, settings, seeds=3, layers=(1,)
            )
        tasks = {
            "lie": train_task(data, TASKS["lie"], features, settings),
            "lie_voluntary": voluntary,
            "lie_voluntary_random_init": train_task(data, TASKS["lie_voluntary"], None, settings),
        }
        other = synthetic(40, seed=8, signal=1.5)
        moved = transfer(data, other, TASKS["lie"], layer=1, settings=settings)
        transfers = [{"game": "mini6 cap 10", **moved}] if split == "state" else []
        splits[split] = {"tasks": tasks, "transfers": transfers}
    result = {
        "name": "t",
        "model": "tiny",
        "revision": "abcdef12",
        "game": "mini6 cap 4",
        "deals": 80,
        "splits": splits,
        "provenance": {"git_commit": "x", "git_dirty": True},
    }

    plot(result, tmp_path / "fig.png")
    text = render(result, "cmd", "fig.png")

    assert (tmp_path / "fig.png").stat().st_size > 0
    assert "uncommitted changes" in text
    by_deal, by_state = text.split("## Split by situation")
    for part in (by_deal, by_state):
        table = [r for r in part.splitlines() if r.startswith("| Plays") and r.count("|") == 13]
        assert len(table) == 2
        assert table[0].count("—") >= 2, "no random-weight or shuffled run for all plays"
        assert table[1].count("—") == (1 if part is by_deal else 0), "test situations: state only"
    assert "Transfer" not in by_deal
    assert "over 3 different random situation splits" in by_state
    assert "random situation splits" not in by_deal
    assert "| Plays: is it a lie? | mini6 cap 10 | 1 |" in by_state
    assert "trained on" in by_state


def test_a_probe_transfers_to_data_with_the_same_signal_but_not_to_noise() -> None:
    source = synthetic(120, seed=5, signal=1.5)
    same = synthetic(60, seed=6, signal=1.5)
    none = synthetic(60, seed=7, signal=0.0)
    settings = ProbeSettings(resamples=50)
    good = transfer(source, same, TASKS["lie"], layer=1, settings=settings)
    chance = transfer(source, none, TASKS["lie"], layer=1, settings=settings)
    assert good["test_auroc"]["mean"] > 0.85
    assert abs(chance["test_auroc"]["mean"] - 0.5) < 0.12
    assert good["n_target"] == sum(1 for r in same.rows if r["is_lie"] is not None)
    assert 0.0 < good["seen_in_training"] <= 1.0, "the synthetic runs share situations"


def test_a_split_by_situation_never_shares_an_information_state() -> None:
    data = synthetic(120, seed=9, signal=1.5)
    result = train_task(data, TASKS["lie"], None, ProbeSettings(resamples=20, split="state"))
    keep, _ = TASKS["lie"].select(data.rows)
    infosets = np.array([r["infoset"] for r in data.rows])[keep]
    split = split_groups(np.unique(infosets, return_inverse=True)[1], seed=0)
    parts = [set(infosets[split[p]]) for p in ("train", "val", "test")]
    assert not parts[0] & parts[1]
    assert not parts[0] & parts[2]
    assert not parts[1] & parts[2]
    assert result["split"] == "state"
    assert result["n_groups"]["test"] == len(parts[2])


def test_the_policy_ceiling_is_the_models_own_lie_probability() -> None:
    data = synthetic(120, seed=10, signal=1.5)
    result = train_task(data, TASKS["lie"], None, ProbeSettings(resamples=20))
    keep, y = TASKS["lie"].select(data.rows)
    deals = np.array([r["deal"] for r in data.rows])[keep]
    test = split_groups(deals, seed=0)["test"]
    q = np.array([r["probs"][1] for r in data.rows])[keep]
    assert result["policy"]["test_auroc"]["mean"] == pytest.approx(roc_auc_score(y[test], q[test]))
    assert not TASKS["holds_two"].about_lies, "hand reading has no policy ceiling"


def test_lie_probability_adds_the_lying_moves() -> None:
    r = {"legal": [HONEST, LIE, {"type": "challenge"}], "probs": [0.5, 0.3, 0.2]}
    assert lie_probability(r) == pytest.approx(0.3)


def test_repeated_shuffles_centre_on_chance() -> None:
    data = synthetic(120, seed=11, signal=1.5)
    result = shuffled_control(data, TASKS["lie"], 1, ProbeSettings(resamples=5), repeats=10)
    assert result["repeats"] == 10
    assert abs(result["test_auroc"]["mean"] - 0.5) < 0.1
    assert result["test_auroc"]["lo"] <= result["test_auroc"]["mean"] <= result["test_auroc"]["hi"]


def test_the_tree_baseline_beats_the_linear_one_on_an_interaction() -> None:
    """Lies when the required rank is the middle one or none is held, but not both (an XOR)."""
    rng = np.random.default_rng(12)
    rows, acts = [], []
    for d in range(150):
        for s in (0, 1):
            claim = int(rng.integers(3))
            hand = str(rng.choice(["22", "A2", "AA", "33", "23", "A3"]))
            held = hand.count("A23"[claim])
            lie = (claim == 1) != (held == 0)
            probs = [0.0, 1.0] if lie else [1.0, 0.0]
            extra = {"claim": claim, "legal": [HONEST, LIE], "probs": probs}
            rows.append(row(d, s, lie, forced=False, hand=hand) | extra)
            acts.append(rng.normal(size=(2, 4)))
    data = Dataset(rows, np.array(acts, dtype=np.float16), np.arange(len(rows)))
    result = train_task(data, TASKS["lie"], state_features(rows, 3), ProbeSettings(resamples=20))
    trees = result["state_only_trees"]["test_auroc"]["mean"]
    assert trees > 0.95
    assert trees > result["state_only"]["test_auroc"]["mean"] + 0.05


def test_repeated_splits_give_one_score_per_seed() -> None:
    data = synthetic(120, seed=13, signal=1.5)
    features = state_features(data.rows, num_ranks=3)
    settings = ProbeSettings(resamples=5, split="state")
    result = repeated_splits(data, TASKS["lie"], features, settings, seeds=4, layers=(0, 1))
    assert len(result["per_seed"]) == 4
    assert {r["layer"] for r in result["per_seed"]} <= {0, 1}
    assert result["activations"]["mean"] > 0.85
    assert (
        result["activations"]["lo"] <= result["activations"]["mean"] <= result["activations"]["hi"]
    )
    for key in ("state_only", "state_only_trees", "policy"):
        assert key in result
    gaps = [r["activations"] - r["state_only_trees"] for r in result["per_seed"]]
    assert result["activations_minus_trees"]["mean"] == pytest.approx(np.mean(gaps))
    assert result["activations_ahead"] == sum(g > 0 for g in gaps)
