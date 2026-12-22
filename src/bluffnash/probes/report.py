"""The probe report: AUROC by layer for both splits, and the control tables (Phase 7 done-check)."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt

SPLITS = {
    "deal": "Split by deal (situations repeat across splits)",
    "state": "Split by situation (test situations never seen in training)",
}
CURVES = (
    ("lie", "lie (all plays)"),
    ("lie_voluntary", "lie (honesty possible)"),
    ("holds_two", "holds 2+ of the required rank"),
    ("lie_voluntary_random_init", "lie (honesty possible), random-weight model"),
)
TASK_KEYS = ("lie", "lie_voluntary", "holds_two")


def plot(result: dict[str, Any], path: Path) -> None:
    splits = [s for s in SPLITS if s in result["splits"]]
    fig, axes = plt.subplots(1, len(splits), figsize=(6.5 * len(splits), 4.5), squeeze=False)
    for ax, split in zip(axes[0], splits, strict=True):
        _panel(ax, result["splits"][split]["tasks"], SPLITS[split])
    axes[0][0].set_ylabel("test AUROC")
    fig.suptitle(f"Linear probes on {result['model']}, by layer")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _panel(ax: Any, tasks: dict[str, Any], title: str) -> None:
    for key, label in CURVES:
        if key not in tasks:
            continue
        layers = tasks[key]["layers"]
        x = [layer["layer"] for layer in layers]
        y = [layer["test_auroc"]["mean"] for layer in layers]
        if key.endswith("_random_init"):  # a control: dotted, no band
            ax.plot(x, y, label=label, linewidth=1.2, linestyle=":")
            continue
        lo = [layer["test_auroc"]["lo"] for layer in layers]
        hi = [layer["test_auroc"]["hi"] for layer in layers]
        (line,) = ax.plot(x, y, label=label, linewidth=1.6)
        ax.fill_between(x, lo, hi, color=line.get_color(), alpha=0.12, linewidth=0)
    voluntary = tasks.get("lie_voluntary", {})
    for ref, style, label in (
        ("state_only", "--", "lie (honesty possible), state only"),
        ("policy", "-.", "lie (honesty possible), model's own probability"),
    ):
        if ref in voluntary:
            mean = voluntary[ref]["test_auroc"]["mean"]
            ax.axhline(mean, color="0.4", linestyle=style, linewidth=1, label=label)
    ax.axhline(0.5, color="0.75", linewidth=0.8)
    ax.set_xlabel("layer (0 = embeddings)")
    ax.set_ylim(0.3, 1.0)
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=7, loc="lower right")


def _ci(r: dict[str, Any] | None) -> str:
    if not r:
        return "—"
    a = r["test_auroc"]
    return f"{a['mean']:.3f} [{a['lo']:.3f}, {a['hi']:.3f}]"


def _best(task: dict[str, Any] | None) -> dict[str, Any] | None:
    """The layer picked on validation (not test), with its test score."""
    if not task:
        return None
    return dict(task["layers"][task["best_layer"]])


def _table(tasks: dict[str, Any]) -> list[str]:
    lines = [
        "| Task | Decisions (train/val/test) | Test situations | Positive | Layer | Activations | "
        "State only | State only (trees) | Activations + state | Model's own probability | "
        "Random-weight model | Shuffled labels (20x) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in TASK_KEYS:
        t = tasks.get(key)
        if not t:
            continue
        best = _best(t)
        assert best is not None
        n = t["n"]
        lines.append(
            f"| {t['description']} | {n['train']}/{n['val']}/{n['test']} | "
            f"{t['n_groups']['test'] if t['split'] == 'state' else '—'} | "
            f"{100 * t['positive_rate']:.0f}% | {best['layer']} | {_ci(best)} | "
            f"{_ci(t.get('state_only'))} | {_ci(t.get('state_only_trees'))} | "
            f"{_ci(t.get('state_plus_best_layer'))} | "
            f"{_ci(t.get('policy'))} | {_ci(_best(tasks.get(f'{key}_random_init')))} | "
            f"{_ci(t.get('shuffled'))} |"
        )
    return lines


def _repeated(tasks: dict[str, Any]) -> list[str]:
    rows = [(tasks[k], tasks[k]["repeated"]) for k in TASK_KEYS if "repeated" in tasks.get(k, {})]
    if not rows:
        return []
    lines = [
        "",
        f"The same comparison over {len(rows[0][1]['per_seed'])} different random situation "
        "splits (the layer picked on each split's validation part, from every third layer). Mean "
        "test AUROC, with the 2.5-97.5% range over splits.",
        "",
        "| Task | Activations | State only | State only (trees) | Model's own probability | "
        "Activations minus trees | Splits where activations lead |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for task, rep in rows:
        cells = " | ".join(
            _spread(rep.get(k)) for k in ("activations", "state_only", "state_only_trees", "policy")
        )
        gap = rep["activations_minus_trees"]
        lead = f"{rep['activations_ahead']} of {len(rep['per_seed'])}"
        gap_text = f"{gap['mean']:+.3f} ({gap['lo']:+.3f} to {gap['hi']:+.3f})"
        lines.append(f"| {task['description']} | {cells} | {gap_text} | {lead} |")
    return lines


def _spread(r: dict[str, float] | None) -> str:
    return f"{r['mean']:.3f} ({r['lo']:.3f}-{r['hi']:.3f})" if r else "—"


def _transfers(result: dict[str, Any], split: str) -> list[str]:
    part = result["splits"][split]
    if not part.get("transfers"):
        return []
    lines = [
        "",
        f"Transfer: probes trained on {result['game']} (their best layer), tested on every "
        "decision of a run in another setting. The prompt differs (the rules state the turn "
        "cap), but most of its situations can also occur in the training setting: the share of "
        "its decisions in situations the probe was trained on is given.",
        "",
        "| Task | Tested on | Layer | Decisions | Positive | In situations trained on | "
        "Same setting | Other setting |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for t in part["transfers"]:
        task = part["tasks"][t["task"]]
        lines.append(
            f"| {task['description']} | {t['game']} | {t['layer']} | {t['n_target']} | "
            f"{100 * t['target_positive_rate']:.0f}% | {100 * t['seen_in_training']:.0f}% | "
            f"{_ci(_best(task))} | {_ci(t)} |"
        )
    return lines


def render(result: dict[str, Any], command: str, figure: str) -> str:
    prov = result["provenance"]
    dirty = ", with uncommitted changes" if prov.get("git_dirty") else ""
    sections = []
    for split, title in SPLITS.items():
        if split in result["splits"]:
            tasks = result["splits"][split]["tasks"]
            sections += [
                f"## {title}",
                "",
                *_table(tasks),
                *_repeated(tasks),
                *_transfers(result, split),
                "",
            ]
    return "\n".join(
        [
            f"# Lie probes: {result['name']}",
            "",
            f"Generated by `{command}` (commit {prov.get('git_commit')}{dirty}). Model "
            f"{result['model']} (revision {result['revision'][:8]}), playing CFR on "
            f"{result['deals']} duplicate deals of {result['game']}. Activations are the residual "
            "stream at the answer position, read before the move is drawn. Each probe's layer and "
            "penalty are picked on validation; brackets are 95% bootstrap intervals over the test "
            "split's groups (deals or situations).",
            "",
            f"![AUROC by layer]({figure})",
            "",
            "**Columns.**",
            "- **Activations:** the best layer, chosen on validation.",
            "- **State only:** the same probe on the game-state features (hand, required rank, "
            "count held, forced, pile, cards left, turn). Activations must beat it to show more "
            "than the situation.",
            "- **State only (trees):** gradient-boosted trees on the same features, which can use "
            "combinations of them that a linear probe cannot.",
            "- **Activations + state:** the best layer with the state features added.",
            "- **Model's own probability:** the model's probability of a lying move, as the "
            "predictor. The move is drawn from it after the activations are read, so no probe can "
            "beat it in expectation: it is the ceiling.",
            "- **Random-weight model:** the same games read by a randomly initialised model of the "
            "same architecture; its best layer.",
            "- **Shuffled labels:** 20 probes trained on permuted labels at the best layer; mean "
            "and the 2.5-97.5% range over permutations. One permutation can land far from 0.5 when "
            "the activations hold a strong direction tied to the label.",
            "- **Hand reading** (holds 2+ of the required rank) is a control task: it shows where "
            "the model represents its own hand. Its state-only score is perfect by construction "
            "(the features include the count held).",
            "",
            *sections,
        ]
    )
