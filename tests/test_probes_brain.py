"""The glowing brain's data (D43): neurons that really follow the game, and readings from probes
that never saw the hand shown."""

import base64
from dataclasses import replace

import numpy as np
import pytest

from bluffnash.probes.brain import LIE_GROUP, BrainSettings, _wires, build_brain, follows, to_page
from bluffnash.probes.mind import sigmoid
from bluffnash.probes.mind_build import Plays, build_atlas, select_plays
from test_probes_mind import SETTINGS, recorded


@pytest.fixture(scope="module")
def built():  # type: ignore[no-untyped-def]
    data = recorded()
    plays = select_plays(data)
    atlas = build_atlas(data, 1, SETTINGS, {})
    moves = [{"type": "play", "cards": c, "claim": 0} for c in ([1, 0, 0], [0, 1, 0])]
    rows = {
        r["infoset"]: r
        | {"legal": moves, "probs": [0.2, 0.8], "claim": 0, "pile_size": i % 3, "turn": i % 4}
        | {"hand_sizes": [2, 2], "seat": 0}
        for i, r in enumerate(data.rows)
    }
    return plays, rows, atlas


def unpack(text: str, dtype: type) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text), dtype=dtype)


def test_a_neuron_follows_a_feature_only_if_both_halves_agree() -> None:
    rng = np.random.default_rng(0)
    feature = rng.normal(size=(80, 1))
    states = rng.normal(size=(80, 1, 3))
    states[:, 0, 0] = 2 * feature[:, 0]
    order = np.random.default_rng(5).permutation(80)
    states[order[:40], 0, 1] = feature[order[:40], 0]
    states[order[40:], 0, 1] = -feature[order[40:], 0]
    score = follows(states, {"g": feature}, seed=5)[0, 0]
    assert score[0] == pytest.approx(1.0)
    assert score[1] == 0.0
    assert score[2] < 0.5


def test_each_hand_is_read_by_the_probes_that_never_saw_it(built) -> None:  # type: ignore[no-untyped-def]
    plays, rows, atlas = built
    moment = [plays.situations[3], plays.situations[8]]
    brain = build_brain(plays, rows, atlas, moment, BrainSettings(lie_quota=2))
    for told, name in zip(brain["info"], moment, strict=True):
        i = plays.situations.index(name)
        state = plays.acts[plays.first[i]].astype(np.float64)
        k = atlas.fold[i]
        expected = sigmoid((atlas.weights[k] * state).sum(axis=1) + atlas.bias[k])
        assert told["read"] == pytest.approx(expected, abs=2e-3)
        assert told["plays"] == [0, 1, 0]
        assert told["lie"]


def test_the_page_data_lines_up(built) -> None:  # type: ignore[no-untyped-def]
    plays, rows, atlas = built
    moment = list(plays.situations[:3])
    brain = build_brain(plays, rows, atlas, moment, BrainSettings(lie_quota=2, wire=0.0))
    layer, group = unpack(brain["layer"], np.uint8), unpack(brain["group"], np.uint8)
    assert len(layer) == len(group) == brain["n"]
    assert len(unpack(brain["act"], np.int8)) == 3 * brain["n"]
    assert layer.min() == 1
    assert (group == LIE_GROUP).sum() == 2 * (atlas.layers - 1)


def test_wires_join_the_most_alike_neurons_one_layer_apart_in_one_group() -> None:
    rng = np.random.default_rng(0)
    z = rng.normal(size=(500, 3, 3))
    z[:, 2, 1] = -z[:, 1, 0]  # follows neuron 0 of the layer before, upside down
    z[:, 2, 2] = z[:, 1, 1]  # just as alike, but in another group
    layer, neuron = np.array([1, 1, 2, 2]), np.array([0, 1, 1, 2])
    group = np.array([0, 0, 0, 3])
    assert _wires(z, layer, neuron, group, 0.5).tolist() == [[0, 2]]
    assert _wires(z, layer, neuron, group, 2.0).shape == (0, 2)


def test_it_refuses_a_wrong_atlas_or_an_unrecorded_hand(built) -> None:  # type: ignore[no-untyped-def]
    plays, rows, atlas = built
    with pytest.raises(ValueError, match="not recorded: nowhere"):
        build_brain(plays, rows, atlas, ["nowhere"])
    other: Plays = replace(plays, situations=plays.situations[::-1])
    with pytest.raises(ValueError, match="another run"):
        build_brain(other, rows, atlas, [])


def test_the_page_takes_its_data_once() -> None:
    assert to_page("const D=__DATA__;", {"n": 1}) == 'const D={"n": 1};'
    with pytest.raises(ValueError, match="__DATA__"):
        to_page("nothing here", {})
