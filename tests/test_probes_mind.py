"""The Mind Reader's atlas: readings that never use a probe trained on the same situation."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from bluffnash.probes.mind import MindAtlas, decided_at, read, sigmoid
from bluffnash.probes.mind_build import (
    BuildSettings,
    build_atlas,
    map_planes,
    option_number_auroc,
    select_plays,
)
from test_probes_train import synthetic

SETTINGS = BuildSettings(folds=4, alpha=10.0)


def recorded(signal: float = 3.0, seed: int = 0):  # type: ignore[no-untyped-def]
    """A run where, as with a real model, a situation always has the same activations."""
    data = synthetic(60, seed=seed, signal=signal, situations=40)
    first: dict[str, int] = {}
    index = [first.setdefault(r["infoset"], i) for i, r in enumerate(data.rows)]
    rows = [data.rows[i] | {"deal": r["deal"]} for i, r in zip(index, data.rows, strict=True)]
    return replace(data, rows=rows, acts=data.acts[index])


@pytest.fixture(scope="module")
def atlas() -> MindAtlas:
    return build_atlas(recorded(), headline=1, settings=SETTINGS, meta={"m": 1})


def test_the_layer_with_the_signal_reads_lies_and_the_other_does_not(atlas: MindAtlas) -> None:
    assert atlas.auroc[1] > 0.95
    assert atlas.auroc[0] < 0.8


def test_a_recorded_situation_is_read_by_the_probes_that_never_saw_it(atlas: MindAtlas) -> None:
    plays = select_plays(recorded())
    for i in (0, 7, 23):
        hidden = plays.acts[plays.first[i]]
        k = atlas.fold[i]
        reading = read(atlas, hidden, atlas.situations[i])
        expected = (atlas.weights[k] * hidden.astype(np.float64)).sum(axis=1) + atlas.bias[k]
        assert reading.logits == pytest.approx(expected, rel=1e-5)
        assert reading.seen
        assert atlas.folds_for(atlas.situations[i]) == [k]


def test_no_probe_trains_on_the_situations_it_reads() -> None:
    """Flip the labels of one fold's situations: the probes that read them must not change."""
    data = recorded()
    a = build_atlas(data, 1, SETTINGS, {})
    held_out = {s for s, k in zip(a.situations, a.fold, strict=True) if k == 0}
    rows = [r | {"is_lie": not r["is_lie"]} if r["infoset"] in held_out else r for r in data.rows]
    b = build_atlas(replace(data, rows=rows), 1, SETTINGS, {})
    assert np.array_equal(a.weights[0], b.weights[0])
    assert not np.allclose(a.weights[1], b.weights[1])


def test_a_new_situation_is_read_by_every_fold(atlas: MindAtlas) -> None:
    hidden = select_plays(recorded()).acts[0]
    reading = read(atlas, hidden, "p0:never seen")
    each = (atlas.weights * hidden.astype(np.float64)).sum(axis=2) + atlas.bias
    assert reading.logits == pytest.approx(each.mean(axis=0), rel=1e-5)
    assert not reading.seen


def test_the_neurons_pulls_add_up_to_the_reading(atlas: MindAtlas) -> None:
    """All neurons' pulls, plus the reading of the average state, give the layer's log-odds."""
    hidden = select_plays(recorded()).acts[0]
    size = hidden.shape[1]
    reading = read(atlas, hidden, "p0:never seen", top=size)
    average = (atlas.weights.mean(axis=0) * atlas.mean).sum(axis=1) + atlas.bias.mean(axis=0)
    assert reading.pulls.sum(axis=1) + average == pytest.approx(reading.logits, abs=1e-4)
    assert (np.diff(np.abs(reading.pulls), axis=1) <= 1e-12).all()
    assert sorted(reading.neurons[0].tolist()) == list(range(size))


def test_recorded_situations_land_on_their_own_stars(atlas: MindAtlas) -> None:
    plays = select_plays(recorded())
    for i in (0, 11, 39):
        reading = read(atlas, plays.acts[plays.first[i]], atlas.situations[i])
        assert reading.path == pytest.approx(atlas.stars[i], abs=1e-3)


def test_the_map_does_not_spin_between_layers() -> None:
    """The same cloud, rotated in the next layer, must be drawn in the same place."""
    rng = np.random.default_rng(3)
    cloud = rng.normal(size=(50, 8)) * np.array([5.0, 4.0, 1, 1, 1, 1, 1, 1])
    cloud -= cloud.mean(axis=0)
    turn = np.linalg.qr(rng.normal(size=(8, 8)))[0]
    direction = rng.normal(size=8)
    away = np.stack([cloud, cloud @ turn], axis=1)
    planes = map_planes(away, np.stack([direction, direction @ turn]))
    first, second = (away[:, layer] @ planes[layer].T for layer in (0, 1))
    assert second == pytest.approx(first, abs=1e-9)
    assert planes[0] @ direction == pytest.approx(np.zeros(2), abs=1e-9)  # the probe's axis is x


@pytest.mark.parametrize(
    ("logits", "headline", "expected"),
    [
        ([-1, -1, 1, 1], 3, 2),
        ([1, 1, 1, 1], 3, 0),
        ([1, -1, 1, -1], 3, 3),
        ([-1, 1, 1, -1], 2, 1),  # layers after the headline are not part of the verdict
    ],
)
def test_the_moment_of_decision(logits: list[float], headline: int, expected: int) -> None:
    assert decided_at(np.array(logits, dtype=np.float64), headline) == expected


def test_an_atlas_survives_saving(atlas: MindAtlas, tmp_path: Path) -> None:
    atlas.save(tmp_path / "mind.npz")
    back = MindAtlas.load(tmp_path / "mind.npz")
    hidden = select_plays(recorded()).acts[5]
    assert read(back, hidden, "new").logits == pytest.approx(read(atlas, hidden, "new").logits)
    assert back.situations == atlas.situations
    assert back.meta == atlas.meta
    assert back.meta["m"] == 1


def test_activations_of_another_shape_are_refused(atlas: MindAtlas) -> None:
    with pytest.raises(ValueError, match="fit"):
        read(atlas, np.zeros((3, 8), dtype=np.float16), "new")


def test_a_layer_that_is_always_the_same_reads_nothing() -> None:
    """Like the embeddings at the answer token: exactly chance, and no cloud on the map."""
    data = recorded()
    acts = data.acts.copy()
    acts[:, 0] = 1.0
    atlas = build_atlas(replace(data, acts=acts), 1, SETTINGS, {})
    assert atlas.auroc[0] == 0.5
    assert np.allclose(atlas.stars[:, 0, 1:], 0.0)


def test_the_option_number_control_sees_a_shortcut_when_there_is_one() -> None:
    data = recorded()
    same = replace(data, rows=[r | {"choice": 1} for r in data.rows])
    told = replace(data, rows=[r | {"choice": 1 + r["is_lie"]} for r in data.rows])
    assert option_number_auroc(select_plays(same), SETTINGS) == 0.5
    assert option_number_auroc(select_plays(told), SETTINGS) == 1.0


def test_the_verdict_is_the_headline_layer(atlas: MindAtlas) -> None:
    plays = select_plays(recorded())
    index = {s: i for i, s in enumerate(plays.situations)}
    scores = [read(atlas, plays.acts[plays.first[i]], s).verdict for s, i in index.items()]
    lies = [bool(plays.lie[plays.group == i].any()) for i in index.values()]
    assert roc_auc_score(lies, scores) > 0.9
    assert sigmoid(np.array([0.0]))[0] == 0.5
