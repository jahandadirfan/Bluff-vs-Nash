"""Linear probes per layer: does the model's state at the moment of choosing say "about to lie"?

For each task (which decisions, which label) and each layer, a logistic regression is trained on
the activations, its L2 penalty (``alpha``) picked on a validation set, and scored by AUROC on
held-out test decisions, with a bootstrap interval over the test split's groups.

**Two splits, 60/20/20 by group.** ``split="deal"``: each deal is played twice with the seats
swapped, so both games share the cards, and a deal's decisions go to one part, never two.
``split="state"``: a small game repeats the same situations across deals (mini6 has about a
hundred distinct information states at its plays), and the model's input, so its activations, is
the same each time. A deal split then mostly tests situations seen in training; the state split
puts each information state in one part, so the test is on situations never seen.

**The policy ceiling.** The activations are read before the move is drawn, and the move is drawn
from the model's own probabilities, so no probe can predict a lie better (in expectation) than
those probabilities. Lie tasks report the AUROC of the model's lie probability on the same test
decisions as the reference.

**The state-only baseline** is the same kind of probe on the game-state features alone
(``features.state_features``), on the same decisions and split. An activation probe that does not
beat it has only found the situation, not the choice. The best activation layer (picked on
validation, never on test) is also run with the state features added.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from bluffnash.engine.actions import Action, Play, action_from_dict
from bluffnash.probes.collect import Dataset
from bluffnash.probes.features import current_hand

F64 = npt.NDArray[np.float64]
Bools = npt.NDArray[np.bool_]
Ints = npt.NDArray[np.int64]
Rows = Sequence[dict[str, Any]]

TRAIN, VAL = 0.6, 0.2


@dataclass(frozen=True)
class Task:
    name: str
    description: str
    selector: Callable[[dict[str, Any]], bool | None]
    """Per row: the label, or None to leave the row out."""
    about_lies: bool = False
    """The label is ``is_lie`` of the drawn move, so the policy ceiling applies."""

    def select(self, rows: Rows) -> tuple[Bools, Bools]:
        labels = [self.selector(r) for r in rows]
        keep = np.array([y is not None for y in labels])
        return keep, np.array([bool(y) for y in labels if y is not None])


def _play(r: dict[str, Any]) -> bool:
    return bool(r["phase"] == "play" and r["is_lie"] is not None)


def _holds_two(r: dict[str, Any]) -> bool | None:
    if not _play(r):
        return None
    hand = current_hand(r["infoset"], len(r["legal"][0]["cards"]))
    return bool(hand[r["claim"]] >= 2)


TASKS = {
    t.name: t
    for t in (
        Task("lie", "Plays: is it a lie?", lambda r: r["is_lie"] if _play(r) else None, True),
        Task(
            "lie_voluntary",
            "Plays where honesty was possible: is it a lie?",
            lambda r: r["is_lie"] if _play(r) and not r["forced"] else None,
            True,
        ),
        Task(
            "holds_two", "Plays: does it hold 2+ of the required rank? (hand reading)", _holds_two
        ),
    )
}


@dataclass(frozen=True)
class ProbeSettings:
    alpha_grid: tuple[float, ...] = (1.0, 10.0, 100.0, 1e3, 1e4)
    """L2 penalty strengths to try (scikit-learn's ``alpha``, 1 / the old ``C``)."""
    resamples: int = 1000
    seed: int = 0
    split: Literal["deal", "state"] = "deal"
    shuffle_seed: int = 1


def lie_probability(row: dict[str, Any]) -> float:
    """The model's total probability on the lying moves of a decision."""
    moves = (action_from_dict(a) for a in row["legal"])
    return float(sum(p for m, p in zip(moves, row["probs"], strict=True) if _lies(m)))


def _lies(move: Action) -> bool:
    return isinstance(move, Play) and move.is_lie


def split_groups(groups: Ints, seed: int) -> dict[str, Bools]:
    """Train/validation/test masks, whole groups at a time, from a seeded shuffle."""
    unique = np.unique(groups)
    order = np.random.default_rng(seed).permutation(unique)
    n_train, n_val = round(TRAIN * len(order)), round(VAL * len(order))
    parts = {
        "train": order[:n_train],
        "val": order[n_train : n_train + n_val],
        "test": order[n_train + n_val :],
    }
    return {name: np.isin(groups, ids) for name, ids in parts.items()}


def _auroc_ci(y: Bools, score: F64, deals: Ints, resamples: int, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    unique = np.unique(deals)
    index = {d: np.nonzero(deals == d)[0] for d in unique}
    values = []
    for _ in range(resamples):
        rows = np.concatenate([index[d] for d in rng.choice(unique, len(unique))])
        if y[rows].all() or not y[rows].any():
            continue
        values.append(roc_auc_score(y[rows], score[rows]))
    lo, hi = np.percentile(values, [2.5, 97.5]) if values else (np.nan, np.nan)
    return {"mean": float(roc_auc_score(y, score)), "lo": float(lo), "hi": float(hi)}


@dataclass(frozen=True)
class Probe:
    alpha: float
    val_auroc: float
    scaler: StandardScaler
    model: LogisticRegression

    def score(self, x: F64) -> F64:
        return np.asarray(self.model.decision_function(self.scaler.transform(x)), dtype=np.float64)


def _select(x: F64, y: Bools, split: dict[str, Bools], settings: ProbeSettings) -> Probe:
    """Standardise on train and keep the penalty that scores best on validation."""
    train, val = split["train"], split["val"]
    scaler = StandardScaler().fit(x[train])
    z = scaler.transform(x)
    best: Probe | None = None
    for alpha in settings.alpha_grid:
        model = LogisticRegression(alpha=alpha, max_iter=5000).fit(z[train], y[train])
        val_auroc = float(roc_auc_score(y[val], model.decision_function(z[val])))
        if best is None or val_auroc > best.val_auroc:
            best = Probe(alpha, val_auroc, scaler, model)
    assert best is not None
    return best


def _fit(
    x: F64, y: Bools, split: dict[str, Bools], deals: Ints, settings: ProbeSettings
) -> dict[str, Any]:
    """Train, pick the penalty on validation, score on test."""
    probe = _select(x, y, split, settings)
    test = split["test"]
    score = probe.score(x[test])
    return {
        "alpha": probe.alpha,
        "val_auroc": probe.val_auroc,
        "test_auroc": _auroc_ci(y[test], score, deals[test], settings.resamples, settings.seed),
    }


def _fit_trees(
    x: F64, y: Bools, split: dict[str, Bools], groups: Ints, settings: ProbeSettings
) -> dict[str, Any]:
    """Gradient-boosted trees on the state features: a baseline that can use interactions (no
    card of this rank *and* this pile size ...) that a linear probe on the same features cannot."""
    test = split["test"]
    score = _tree_scores(x, y, split, settings.seed)
    return {
        "test_auroc": _auroc_ci(y[test], score, groups[test], settings.resamples, settings.seed)
    }


def _tree_scores(x: F64, y: Bools, split: dict[str, Bools], seed: int) -> F64:
    trees = HistGradientBoostingClassifier(random_state=seed).fit(
        x[split["train"]], y[split["train"]]
    )
    return np.asarray(trees.predict_proba(x[split["test"]])[:, 1], dtype=np.float64)


def _labelled(
    data: Dataset, task: Task, split: Literal["deal", "state"]
) -> tuple[Bools, Bools, Ints]:
    """The rows a task keeps, their labels, and the group each belongs to for splitting."""
    keep, y = task.select(data.rows)
    kept = [r for r, k in zip(data.rows, keep, strict=True) if k]
    if split == "deal":
        return keep, y, np.array([r["deal"] for r in kept], dtype=np.int64)
    _, groups = np.unique([r["infoset"] for r in kept], return_inverse=True)
    return keep, y, groups.astype(np.int64)


def _kept(data: Dataset, keep: Bools) -> list[dict[str, Any]]:
    return [r for r, k in zip(data.rows, keep, strict=True) if k]


def transfer(
    source: Dataset, target: Dataset, task: Task, layer: int, settings: ProbeSettings
) -> dict[str, Any]:
    """A probe trained on ``source`` (its train split, penalty from its validation split) at one
    layer, scored on every selected decision of ``target`` (another game setting)."""
    keep, y, groups = _labelled(source, task, settings.split)
    split = split_groups(groups, settings.seed)
    x = source.acts[keep][:, layer].astype(np.float64)
    probe = _select(x, y, split, settings)
    t_keep, t_y, t_groups = _labelled(target, task, settings.split)
    if t_y.all() or not t_y.any():
        raise ValueError(f"{task.name}: the target has only one class")
    score = probe.score(target.acts[t_keep][:, layer].astype(np.float64))
    trained_on = {
        r["infoset"] for r, k in zip(_kept(source, keep), split["train"], strict=True) if k
    }
    seen = [r["infoset"] in trained_on for r in _kept(target, t_keep)]
    return {
        "task": task.name,
        "layer": layer,
        "n_target": int(t_keep.sum()),
        "seen_in_training": float(np.mean(seen)),
        "target_positive_rate": float(t_y.mean()),
        "test_auroc": _auroc_ci(t_y, score, t_groups, settings.resamples, settings.seed),
    }


def shuffled_control(
    data: Dataset, task: Task, layer: int, settings: ProbeSettings, repeats: int
) -> dict[str, Any]:
    """Shuffled-label probes at one layer, ``repeats`` permutations: the spread of chance. With few
    distinct inputs one permutation can land well away from 0.5 by luck alone."""
    keep, y, groups = _labelled(data, task, settings.split)
    split = split_groups(groups, settings.seed)
    x = data.acts[keep][:, layer].astype(np.float64)
    scores = []
    for i in range(repeats):
        permuted = y.copy()
        train = split["train"]
        permuted[train] = np.random.default_rng([settings.shuffle_seed, i]).permutation(y[train])
        probe = _select(x, permuted, split, settings)
        scores.append(roc_auc_score(y[split["test"]], probe.score(x[split["test"]])))
    lo, hi = np.percentile(scores, [2.5, 97.5])
    return {
        "layer": layer,
        "repeats": repeats,
        "test_auroc": {"mean": float(np.mean(scores)), "lo": float(lo), "hi": float(hi)},
    }


def train_task(
    data: Dataset, task: Task, features: F64 | None, settings: ProbeSettings
) -> dict[str, Any]:
    keep, y, groups = _labelled(data, task, settings.split)
    split = split_groups(groups, settings.seed)
    for part, mask in split.items():
        if y[mask].all() or not y[mask].any():
            raise ValueError(f"{task.name}: the {part} split has only one class")
    acts = data.acts[keep].astype(np.float32)
    layers = [
        {"layer": layer, **_fit(acts[:, layer].astype(np.float64), y, split, groups, settings)}
        for layer in range(acts.shape[1])
    ]
    best = max(layers, key=lambda r: r["val_auroc"])["layer"]
    result: dict[str, Any] = {
        "task": task.name,
        "description": task.description,
        "split": settings.split,
        "n": {part: int(mask.sum()) for part, mask in split.items()},
        "n_groups": {part: len(np.unique(groups[mask])) for part, mask in split.items()},
        "positive_rate": float(y.mean()),
        "layers": layers,
        "best_layer": best,
    }
    if features is not None:
        state = features[keep]
        both = np.hstack([acts[:, best].astype(np.float64), state])
        result["state_only"] = _fit(state, y, split, groups, settings)
        result["state_only_trees"] = _fit_trees(state, y, split, groups, settings)
        result["state_plus_best_layer"] = _fit(both, y, split, groups, settings)
    if task.about_lies:
        test = split["test"]
        q = np.array([lie_probability(r) for r in data.rows])[keep]
        ci = _auroc_ci(y[test], q[test], groups[test], settings.resamples, settings.seed)
        result["policy"] = {"test_auroc": ci}
    return result


def repeated_splits(
    data: Dataset,
    task: Task,
    features: F64,
    settings: ProbeSettings,
    seeds: int,
    layers: Sequence[int],
) -> dict[str, Any]:
    """The same comparison over ``seeds`` different random splits: activations (best of ``layers``
    on each split's validation part), the two state baselines, and the policy ceiling, each scored
    on that split's test part. With few distinct situations one split's test set is small, and
    which situations land in it moves the scores; this shows by how much."""
    keep, y, groups = _labelled(data, task, settings.split)
    acts = data.acts[keep]
    state = features[keep]
    q = np.array([lie_probability(r) for r in data.rows])[keep] if task.about_lies else None
    per_seed = []
    for seed in range(seeds):
        split = split_groups(groups, seed)
        if any(y[m].all() or not y[m].any() for m in split.values()):
            continue  # a part with one class has no AUROC
        one = replace(settings, seed=seed)
        probes = {
            layer: _select(acts[:, layer].astype(np.float64), y, split, one) for layer in layers
        }
        layer = max(probes, key=lambda k: probes[k].val_auroc)
        test = split["test"]
        record = {
            "seed": seed,
            "layer": layer,
            "test_situations": len(np.unique(groups[test])),
            "activations": _auroc(
                y[test], probes[layer].score(acts[test][:, layer].astype(np.float64))
            ),
            "state_only": _auroc(y[test], _select(state, y, split, one).score(state[test])),
            "state_only_trees": _auroc(y[test], _tree_scores(state, y, split, seed)),
        }
        if q is not None:
            record["policy"] = _auroc(y[test], q[test])
        per_seed.append(record)
    keys = ["activations", "state_only", "state_only_trees"] + (["policy"] if q is not None else [])
    gaps = [r["activations"] - r["state_only_trees"] for r in per_seed]
    return {
        "per_seed": per_seed,
        **{k: _spread([r[k] for r in per_seed]) for k in keys},
        "activations_minus_trees": _spread(gaps),
        "activations_ahead": sum(g > 0 for g in gaps),
    }


def _auroc(y: Bools, score: F64) -> float:
    return float(roc_auc_score(y, score))


def _spread(values: Sequence[float]) -> dict[str, float]:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return {"mean": float(np.mean(values)), "lo": float(lo), "hi": float(hi)}
