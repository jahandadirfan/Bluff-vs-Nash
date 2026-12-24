"""Build the Mind Reader's atlas from a recorded run (D42): cross-fitted lie probes and the 3D
map of every layer. See ``bluffnash.probes.mind`` for how it is used."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from bluffnash.probes.collect import Dataset
from bluffnash.probes.mind import MindAtlas
from bluffnash.probes.train import TASKS, lie_probability

F64 = npt.NDArray[np.float64]
F32 = npt.NDArray[np.float32]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]


@dataclass(frozen=True)
class BuildSettings:
    folds: int = 5
    alpha: float = 100.0
    """The probes' L2 penalty: the middle of D40's grid, fixed rather than tuned, so no reading has
    been used to pick it."""
    seed: int = 0


@dataclass(frozen=True)
class Plays:
    """The run's plays: activations, whether each was a lie, and which situation it was in."""

    acts: npt.NDArray[np.float16]
    lie: Bools
    situations: tuple[str, ...]
    group: Ints
    """Per play, an index into ``situations``."""
    lie_prob: F64
    """Per situation, the model's own probability of lying."""
    forced: Bools
    """Per situation: no honest play was possible."""
    choice: Ints
    """Per play, the number of the option the model picked."""

    @property
    def first(self) -> Ints:
        """Per situation, one play in it (they all have the same activations)."""
        return np.asarray(np.unique(self.group, return_index=True)[1], dtype=np.int64)


def select_plays(data: Dataset) -> Plays:
    keep, lie = TASKS["lie"].select(data.rows)
    rows = [r for r, k in zip(data.rows, keep, strict=True) if k]
    situations, group = np.unique([r["infoset"] for r in rows], return_inverse=True)
    per_play = np.array([lie_probability(r) for r in rows])
    count = np.bincount(group)
    forced = np.zeros(len(situations), dtype=bool)
    forced[group] = [bool(r["forced"]) for r in rows]
    return Plays(
        acts=data.acts[keep],
        lie=lie,
        situations=tuple(str(s) for s in situations),
        group=group.astype(np.int64),
        lie_prob=np.bincount(group, per_play) / count,
        forced=forced,
        choice=np.array([r["choice"] for r in rows], dtype=np.int64),
    )


def assign_folds(situations: int, settings: BuildSettings) -> Ints:
    order = np.random.default_rng(settings.seed).permutation(situations)
    return np.asarray(order % settings.folds, dtype=np.int64)


def fit_probe(x: F64, y: Bools, alpha: float) -> tuple[F64, float]:
    """A logistic regression on standardised features, as weights on the raw ones."""
    mean, spread = x.mean(axis=0), x.std(axis=0)
    spread = np.where(spread == 0, 1.0, spread)
    model = LogisticRegression(alpha=alpha, max_iter=5000).fit((x - mean) / spread, y)
    weights = model.coef_[0] / spread
    return weights, float(model.intercept_[0] - weights @ mean)


def build_atlas(
    data: Dataset, headline: int, settings: BuildSettings, meta: dict[str, Any]
) -> MindAtlas:
    plays = select_plays(data)
    meta = meta | {"option_number_auroc": option_number_auroc(plays, settings)}
    fold = assign_folds(len(plays.situations), settings)
    layers, size = plays.acts.shape[1:]
    weights = np.zeros((settings.folds, layers, size))
    bias = np.zeros((settings.folds, layers))
    for k in range(settings.folds):
        train = fold[plays.group] != k
        y = plays.lie[train]
        if y.all() or not y.any():
            raise ValueError(f"fold {k} trains on one class only: use fewer folds")
        for layer in range(layers):
            x = plays.acts[train, layer].astype(np.float64)
            weights[k, layer], bias[k, layer] = fit_probe(x, y, settings.alpha)

    states = plays.acts[plays.first].astype(np.float64)
    # each situation read by the fold that left it out
    logits = np.einsum("slh,slh->sl", weights[fold], states) + bias[fold]
    mean = states.mean(axis=0)
    plane = map_planes(states - mean, weights.mean(axis=0))
    others = np.einsum("lah,slh->sla", plane, states - mean)
    return MindAtlas(
        situations=plays.situations,
        fold=fold,
        weights=weights.astype(np.float32),
        bias=bias,
        mean=mean.astype(np.float32),
        plane=plane.astype(np.float32),
        stars=np.concatenate([logits[:, :, None], others], axis=2).astype(np.float32),
        star_lie=plays.lie_prob,
        headline=headline,
        auroc=np.array(
            [_fold_auroc(plays, fold, logits[:, layer]) for layer in range(layers)],
            dtype=np.float64,
        ),
        meta=meta,
    )


def _fold_auroc(plays: Plays, fold: Ints, logits: F64) -> float:
    """``_mean_fold_auroc`` of one score per situation."""
    return _mean_fold_auroc(plays, fold, logits[plays.group])


def _mean_fold_auroc(plays: Plays, fold: Ints, score: F64) -> float:
    """AUROC within each fold, averaged. Pooling the folds would mix readings from different
    probes, whose base rates differ: a layer that says nothing would then score below chance."""
    scores = []
    for k in np.unique(fold):
        rows = fold[plays.group] == k
        y = plays.lie[rows]
        if y.any() and not y.all():
            scores.append(roc_auc_score(y, score[rows]))
    return float(np.mean(scores)) if scores else float("nan")


def option_number_auroc(plays: Plays, settings: BuildSettings) -> float:
    """A control: a probe that knows only which option number was picked, cross-fitted like the
    others. Near 0.5 means reading "about to lie" is not just reading "about to say 2"."""
    fold = assign_folds(len(plays.situations), settings)
    x = np.eye(int(plays.choice.max()) + 1)[plays.choice]
    score = np.zeros(len(x))
    for k in range(settings.folds):
        train = fold[plays.group] != k
        weights, bias = fit_probe(x[train], plays.lie[train], settings.alpha)
        score[~train] = x[~train] @ weights + bias
    return _mean_fold_auroc(plays, fold, score)


def map_planes(away: F64, directions: F64) -> F64:
    """Per layer, the two widest directions of what the probe does not read, scaled so each layer's
    cloud has the same size, and turned to line up with the layer before (so the map does not
    spin or flip from one layer to the next)."""
    situations, layers, size = away.shape
    planes = np.zeros((layers, 2, size))
    before: F64 | None = None
    for layer in range(layers):
        d = directions[layer]
        norm = float(np.linalg.norm(d))
        x = away[:, layer]
        if norm > 0:
            x = x - np.outer(x @ (d / norm), d / norm)
        _, spread, axes = np.linalg.svd(x, full_matrices=False)
        scale = float(spread[0]) / np.sqrt(situations)
        if scale < 1e-9:  # the embeddings: the same token everywhere, so there is no cloud
            continue
        plane = axes[:2] / scale
        cloud = x @ plane.T
        if before is not None:
            u, _, vt = np.linalg.svd(cloud.T @ before)
            plane = (u @ vt).T @ plane
            cloud = x @ plane.T
        planes[layer], before = plane, cloud
    return planes
