"""The data behind the glowing brain (D43): one moment of the game, played with every hand it was
recorded with, and which of the model's neurons light up for each.

A "neuron" is one coordinate of the residual stream at one layer. It is coloured by what it
follows across the recorded situations (the model's cards, the rank it must claim, the state of the
table), and only if that holds in both halves of a random split. The neurons that move the lie
reading most form a fourth group. Brightness is recorded activity. Where a neuron sits is not:
``web/brain/template.html`` draws the brain and places them.
"""

import base64
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from bluffnash.probes.mind import MindAtlas, sigmoid
from bluffnash.probes.mind_build import Plays

F64 = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

GROUPS = ("cards", "claim", "table")
LIE_GROUP = len(GROUPS)


@dataclass(frozen=True)
class BrainSettings:
    quota: tuple[int, int, int] = (15, 13, 14)
    """Neurons per layer that follow the cards, the claim and the table, at most."""
    lie_quota: int = 18
    """Neurons per layer that move the lie reading most."""
    follows: float = 0.5
    """The correlation both halves must reach before a neuron is said to follow something."""
    wire: float = 0.5
    """The correlation between two neurons, one layer apart, that draws a wire."""
    seed: int = 0


def features(rows: Sequence[dict[str, Any]]) -> dict[str, F64]:
    """What the model could follow, one row per situation."""
    held = [np.max([a["cards"] for a in r["legal"]], axis=0) for r in rows]
    ranks = len(held[0])
    table = [[r["pile_size"], r["turn"], r["hand_sizes"][1 - r["seat"]]] for r in rows]
    return {
        "cards": np.array(held, dtype=np.float64),
        "claim": np.array([[r["claim"] == k for k in range(ranks)] for r in rows], np.float64),
        "table": np.array(table, dtype=np.float64),
    }


def _correlations(states: F64, feature: F64) -> F64:
    x, f = states - states.mean(axis=0), feature - feature.mean()
    scale = np.sqrt((x**2).sum(axis=0) * (f**2).sum())
    return np.asarray(
        np.divide(np.einsum("slh,s->lh", x, f), scale, out=np.zeros_like(scale), where=scale > 0)
    )


def follows(states: F64, groups: dict[str, F64], seed: int) -> F64:
    """(groups, layers, hidden size): the strongest correlation with any feature of the group, as
    the weaker of two halves of the situations, or 0 if the halves disagree on its sign."""
    order = np.random.default_rng(seed).permutation(len(states))
    halves = order[: len(order) // 2], order[len(order) // 2 :]
    out = np.zeros((len(groups), *states.shape[1:]))
    for g, feature in enumerate(groups.values()):
        for column in feature.T:
            a, b = (_correlations(states[h], column[h]) for h in halves)
            both = np.where(a * b > 0, np.minimum(np.abs(a), np.abs(b)), 0.0)
            out[g] = np.maximum(out[g], both)
    return out


def _choose(pull: F64, score: F64, settings: BrainSettings) -> tuple[Ints, Ints, Ints]:
    """(layer, neuron, group) of every neuron shown. Layer 0 is left out: it is the same for every
    decision."""
    best = score.argmax(axis=0)
    picked: list[tuple[int, int, int]] = []
    for layer in range(1, score.shape[1]):
        lie = np.argsort(-np.abs(pull[:, layer]).max(axis=0))[: settings.lie_quota]
        picked += [(layer, int(i), LIE_GROUP) for i in lie]
        for g, quota in enumerate(settings.quota):
            s = np.where(best[layer] == g, score[g, layer], 0.0)
            s[lie] = 0.0
            top = [int(i) for i in np.argsort(-s)[:quota] if s[i] > settings.follows]
            picked += [(layer, i, g) for i in top]
    layer, neuron, group = np.array(picked, dtype=np.int64).T
    return layer, neuron, group


def _wires(z: F64, layer: Ints, neuron: Ints, group: Ints, least: float) -> Ints:
    """Each neuron joined to the one a layer on, in its group, that moves most like it."""
    out = []
    for at in range(1, int(layer.max())):
        a, b = np.nonzero(layer == at)[0], np.nonzero(layer == at + 1)[0]
        alike = np.abs(z[:, at][:, neuron[a]].T @ z[:, at + 1][:, neuron[b]]) / len(z)
        alike *= group[a][:, None] == group[b][None]
        for row, i in zip(alike, a, strict=True):
            if row.max() > least:
                out.append((int(i), int(b[row.argmax()])))
    return np.array(out, dtype=np.int64).reshape(-1, 2)


def _pack(values: npt.NDArray[Any], dtype: npt.DTypeLike) -> str:
    return base64.b64encode(values.astype(dtype).tobytes()).decode()


def _told(row: dict[str, Any], plays: Plays, i: int, reading: F64) -> dict[str, Any]:
    """What the model held and did, in the page's words."""
    best = int(np.argmax(row["probs"]))
    move = row["legal"][best]
    return {
        "hand": row["infoset"].split(":")[1].split(" ")[0],
        "plays": move["cards"],
        "claim": move["claim"],
        "p": round(float(row["probs"][best]), 2),
        "lie": sum(move["cards"]) != move["cards"][move["claim"]],
        "plie": round(float(plays.lie_prob[i]), 2),
        "forced": bool(plays.forced[i]),
        "read": np.round(reading, 3).tolist(),
    }


def build_brain(
    plays: Plays,
    rows: dict[str, dict[str, Any]],
    atlas: MindAtlas,
    moment: Sequence[str],
    settings: BrainSettings | None = None,
) -> dict[str, Any]:
    """``rows``: a recorded decision per situation. ``moment``: the situations to show, the same
    moment with different hands."""
    settings = settings or BrainSettings()
    if plays.situations != atlas.situations:
        raise ValueError("the atlas was built from another run")
    missing = [s for s in moment if s not in plays.situations]
    if missing:
        raise ValueError(f"not recorded: {', '.join(missing)}")
    shown = [plays.situations.index(s) for s in moment]
    states = plays.acts[plays.first].astype(np.float64)
    spread = states.std(axis=0)
    z = (states - states.mean(axis=0)) / np.where(spread > 0, spread, 1.0)
    # each hand's pulls come from the probes that never saw that situation
    pull = z[shown] * atlas.weights[atlas.fold[shown]] * spread
    score = follows(states, features([rows[s] for s in plays.situations]), settings.seed)
    layer, neuron, group = _choose(pull, score, settings)

    strongest = np.abs(pull).max(axis=(0, 2))[layer]
    pulls = pull[:, layer, neuron] / np.where(strongest > 0, strongest, 1.0)
    activity = np.clip(z[shown][:, layer, neuron] / 2.5, -1, 1)
    light = np.where(group == LIE_GROUP, np.sign(pulls) * np.abs(pulls) ** 0.6, activity)
    readings = sigmoid(atlas.stars[shown, :, 0].astype(np.float64))
    return {
        "n": len(layer),
        "layer": _pack(layer, np.uint8),
        "group": _pack(group, np.uint8),
        "act": _pack(np.round(light * 127), np.int8),
        "wires": _pack(_wires(z, layer, neuron, group, settings.wire), np.uint16),
        "info": [
            _told(rows[s], plays, i, r) for s, i, r in zip(moment, shown, readings, strict=True)
        ],
        "follows": round(float((score.max(axis=0) > settings.follows).mean()), 3),
    }


def to_page(template: str, brain: dict[str, Any]) -> str:
    if template.count("__DATA__") != 1:
        raise ValueError("the template needs one __DATA__ mark")
    return template.replace("__DATA__", json.dumps(brain))
