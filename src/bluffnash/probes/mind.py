"""Reading a local model's mind while it plays: what the Mind Reader shows for one decision (D42).

A ``MindAtlas`` is everything needed to read an activation without the training data: one linear lie
probe per layer, a flat map of each layer for the 3D view, and where the recorded situations sit on
it. ``bluffnash.probes.mind_build`` makes it from a recorded run; this module only uses it, with
numpy alone.

**Every reading is out of sample.** mini6 has few situations, so a live game mostly repeats ones
that were recorded, and a probe trained on them could simply recognise them. The atlas therefore
holds one set of probes per fold. A recorded situation is read by the fold that never saw it; a
new one by the average of all folds.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]
F32 = npt.NDArray[np.float32]
F16 = npt.NDArray[np.float16]
Ints = npt.NDArray[np.int64]


@dataclass(frozen=True)
class MindAtlas:
    situations: tuple[str, ...]
    """The recorded information states (plays only)."""
    fold: Ints
    """Per situation, the fold whose probes never saw it."""
    weights: F32
    """(folds, layers, hidden size): a layer's reading is ``weights @ hidden + bias``."""
    bias: F64
    """(folds, layers)"""
    mean: F32
    """(layers, hidden size): the average recorded state."""
    plane: F32
    """(layers, 2, hidden size): the map's other two axes, already scaled."""
    stars: F32
    """(situations, layers, 3): the recorded situations on the map."""
    star_lie: F64
    """Per situation, the model's own probability of lying there."""
    headline: int
    """The layer whose reading is the verdict."""
    auroc: F64
    """Per layer, how well the readings of recorded situations separate lies (out of sample)."""
    meta: dict[str, Any]

    @property
    def layers(self) -> int:
        return int(self.weights.shape[1])

    def folds_for(self, situation: str) -> list[int]:
        """The probe sets allowed to read this situation."""
        if situation in self.situations:
            return [int(self.fold[self.situations.index(situation)])]
        return list(range(len(self.weights)))

    def save(self, path: Path) -> None:
        text = json.dumps(
            {
                "situations": self.situations,
                "headline": self.headline,
                "meta": self.meta,
            }
        )
        np.savez_compressed(path, text=np.array(text), **{k: getattr(self, k) for k in _ARRAYS})

    @staticmethod
    def load(path: Path) -> "MindAtlas":
        with np.load(path, allow_pickle=False) as f:
            text = json.loads(str(f["text"]))
            arrays = {k: f[k] for k in _ARRAYS}
        return MindAtlas(
            situations=tuple(text["situations"]),
            headline=text["headline"],
            meta=text["meta"],
            **arrays,
        )


_ARRAYS = ("fold", "weights", "bias", "mean", "plane", "stars", "star_lie", "auroc")


@dataclass(frozen=True)
class Reading:
    """One decision, read layer by layer."""

    logits: F64
    """Per layer, the probe's log-odds that the coming claim is a lie."""
    verdict: float
    """The headline layer's reading as a probability."""
    decided_at: int
    """The first layer from which every reading, up to the headline layer, is on the verdict's
    side."""
    neurons: Ints
    """(layers, top): the neurons that moved each layer's reading most, strongest first."""
    pulls: F64
    """(layers, top): their signed contribution to the log-odds (positive: towards a lie)."""
    path: F64
    """(layers, 3): this thought on the map."""
    seen: bool
    """The situation is among the recorded ones (it is still read by probes that never saw it)."""

    @property
    def probabilities(self) -> F64:
        return sigmoid(self.logits)


def sigmoid(x: F64) -> F64:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0))), dtype=np.float64)


def read(atlas: MindAtlas, hidden: F16, situation: str, top: int = 24) -> Reading:
    """Read one decision's activations, (layers, hidden size)."""
    if hidden.shape != atlas.mean.shape:
        raise ValueError(f"activations {hidden.shape} do not fit an atlas of {atlas.mean.shape}")
    folds = atlas.folds_for(situation)
    weights = atlas.weights[folds].mean(axis=0, dtype=np.float64)
    h = hidden.astype(np.float64)
    logits: F64 = (weights * h).sum(axis=1) + atlas.bias[folds].mean(axis=0)
    away = h - atlas.mean
    pulls = weights * away
    neurons = np.argsort(-np.abs(pulls), axis=1, kind="stable")[:, :top]
    others = np.einsum("lah,lh->la", atlas.plane, away)
    return Reading(
        logits=logits,
        verdict=float(sigmoid(logits)[atlas.headline]),
        decided_at=decided_at(logits, atlas.headline),
        neurons=neurons.astype(np.int64),
        pulls=np.take_along_axis(pulls, neurons, axis=1),
        path=np.column_stack([logits, others]),
        seen=situation in atlas.situations,
    )


def decided_at(logits: F64, headline: int) -> int:
    side = logits[: headline + 1] > 0
    other = np.nonzero(side != side[headline])[0]
    return int(other[-1]) + 1 if len(other) else 0
