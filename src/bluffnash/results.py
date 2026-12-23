"""The results report (Phase 8): every headline number and figure, generated from run outputs.

Reads the JSON each phase writes (``results/cfr/*/run.json``, ``results/eval/*/metrics.json``,
``results/adaptive/*/metrics.json``, the probe results) and writes ``reports/results.md`` with
three figures. Nothing is typed in by hand: rerunning a phase and then this report updates every
number. A missing run leaves its section saying which command produces it.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # files only, no window
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Light-mode inks and the first categorical slots of the reference palette (validated set).
TEXT, TEXT_2, GRID = "#191919", "#666666", "#dddddd"
SERIES = ("#257de0", "#f47230", "#00b894")

Json = dict[str, Any]


@dataclass(frozen=True)
class Inputs:
    cfr: dict[str, Json] = field(default_factory=dict)
    """Solver runs by name (``run.json``)."""
    evals: dict[str, Json] = field(default_factory=dict)
    """Evaluations by name (``metrics.json``)."""
    adaptive: Json | None = None
    probes: Json | None = None
    probe_run: Json | None = None
    """The probe run's own summary (decisions, plays, lies)."""

    @classmethod
    def load(
        cls,
        cfr: list[Path],
        evals: list[Path],
        adaptive: Path | None,
        probes: Path | None,
    ) -> "Inputs":
        probe_summary = probes.parent / "summary.json" if probes else None
        return cls(
            cfr={p.name: j for p in cfr if (j := _read(p / "run.json")) is not None},
            evals={p.name: j for p in evals if (j := _read(p / "metrics.json")) is not None},
            adaptive=_read(adaptive / "metrics.json") if adaptive else None,
            probes=_read(probes) if probes else None,
            probe_run=_read(probe_summary) if probe_summary else None,
        )


def _read(path: Path) -> Json | None:
    if not path.is_file():
        return None
    data: Json = json.loads(path.read_text())
    return data


# --- formatting --------------------------------------------------------------------------------


def ci(e: Json | None, pct: bool = False, signed: bool = False) -> str:
    """An estimate with its interval; reads eval (value/low/high) and probe (mean/lo/hi) dicts."""
    if not e or e.get("value", e.get("mean")) is None:
        return "—"
    keys = (("value", "mean"), ("low", "lo"), ("high", "hi"))
    v, lo, hi = (float(e[a] if a in e else e[b]) for a, b in keys)
    scale, unit, digits = (100.0, "%", 1) if pct else (1.0, "", 3)
    fmt = f"{'+' if signed else ''}.{digits}f"
    return f"{v * scale:{fmt}}{unit} [{lo * scale:{fmt}}, {hi * scale:{fmt}}]"


def _row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    align = ["---"] + ["---:"] * (len(header) - 1)
    return [_row(header), _row(align), *(_row(r) for r in rows)]


def _missing(what: str, command: str) -> list[str]:
    return [f"*Not run yet.* {what}: `{command}`", ""]


# --- sections ----------------------------------------------------------------------------------


def _equilibrium(cfr: dict[str, Json]) -> list[str]:
    lines = ["## 1. The equilibrium", ""]
    if not cfr:
        return lines + _missing("Solve it", "uv run python scripts/solve_cfr.py --iterations 3000")
    rows = [
        [
            f"{r['config']['name']} cap {r['config']['max_turns']}",
            f"{r['tree']['infosets']:,}",
            f"{r['tree']['nodes']:,}",
            f"{r['iterations']:,}",
            f"{r['exploitability']:.1e}",
            f"{r['game_value_p0']:+.3f}",
            f"{r['solve_seconds'] / 60:.0f} min",
        ]
        for r in cfr.values()
    ]
    header = ["Game", "Information sets", "Tree nodes", "CFR+ iterations", "Exploitability",
              "First player's value", "Solve time"]  # fmt: skip
    return [
        *lines,
        "CFR+ solves MiniBluff (a 6-card game: 3 ranks, 2 cards each) to near-exact equilibrium. "
        "Exploitability is what a perfect opponent could win per game (win +1, loss -1).",
        "",
        *_table(header, rows),
        "",
    ]


def _player_rows(evals: dict[str, Json]) -> list[tuple[str, Json, int]]:
    """Every scored player once per evaluation (a player scored on two deal sets appears twice)."""
    seen: set[tuple[str, int]] = set()
    rows = []
    for metrics in evals.values():
        for name, p in metrics["players"].items():
            deals = p["counts"]["paired_deals"]
            if (name, deals) not in seen:
                seen.add((name, deals))
                rows.append((name, p, deals))
    return rows


def _one_per_player(rows: list[tuple[str, Json, int]]) -> list[tuple[str, Json, int]]:
    """For figures: each player once, from the evaluation with the most deals."""
    best: dict[str, tuple[str, Json, int]] = {}
    for row in rows:
        if row[0] not in best or row[2] > best[row[0]][2]:
            best[row[0]] = row
    return list(best.values())


def _llms(evals: dict[str, Json]) -> list[str]:
    lines = ["## 2. LLMs against the equilibrium", ""]
    if not evals:
        return lines + _missing(
            "Score them", "uv run python scripts/run_eval.py configs/<run>.yaml"
        )
    rows = []
    for name, p, deals in _player_rows(evals):
        ex = p["exploitability"]
        rows.append(
            [
                name,
                str(deals),
                ci(p["mean_return"], signed=True),
                ci(p["win_rate"], pct=True),
                ci(p["ev_loss"]["all"]),
                ci(p["mistake_rate"], pct=True),
                f"{ex['total']:.3f}" if ex else "not measured",
            ]
        )
    header = ["Player", "Deals", "Mean return vs CFR", "Win rate", "Value lost per decision",
              "Mistakes", "Exploitability"]  # fmt: skip
    return [
        *lines,
        "Each player meets CFR on the same duplicate deals from both seats; 0 is as good as CFR. "
        "Value lost per decision is the expected payoff given up against the best move; a mistake "
        "gives up more than 0.05. Brackets are 95% bootstrap intervals over deals.",
        "",
        *_table(header, rows),
        "",
        "![Mean return against CFR](figures/results_returns.png)",
        "",
        "*Figures show each player once, from its largest evaluation.*",
        "",
        *_paired(evals),
        *_behaviour(evals),
    ]


def _paired(evals: dict[str, Json]) -> list[str]:
    rows = [
        [name, str(d["mean_return"]["n"]), ci(d["mean_return"], signed=True)]
        for metrics in evals.values()
        for name, d in (metrics.get("paired_differences") or {}).items()
        if _is_llm(metrics, d["a"]) and _is_llm(metrics, d["b"])
    ]
    if not rows:
        return []
    return [
        "Paired by deal (the luck of the cards cancels):",
        "",
        *_table(["Difference in mean return per game", "Deals", "Estimate"], rows),
        "",
    ]


def _is_llm(metrics: Json, name: str) -> bool:
    return bool(metrics["players"][name]["spec"]["kind"] == "llm_run")


BEHAVIOURS = (
    ("voluntary_bluff", "Bluffs when honesty was possible"),
    ("call_vs_truth", "Calls a true claim"),
    ("call_vs_uncertain_lie", "Calls a lie it can't disprove"),
)


def _behaviour_rows(evals: dict[str, Json]) -> list[tuple[str, Json, int]]:
    return [r for r in _player_rows(evals) if r[1]["spec"]["kind"] in ("llm_run", "cfr")]


def _behaviour(evals: dict[str, Json]) -> list[str]:
    rows = [
        [f"{name} ({deals} deals)"]
        + [f"{ci(p[k]['player'], pct=True)} vs {ci(p[k]['cfr'], pct=True)}" for k, _ in BEHAVIOURS]
        for name, p, deals in _behaviour_rows(evals)
    ]
    return [
        "How they bluff and call: the player's rate against CFR's probability **at the same "
        "spots**, so a difference is a difference in behaviour, not in the situations reached.",
        "",
        *_table(["Player", *(label for _, label in BEHAVIOURS)], rows),
        "",
        "![Bluffing and calling against CFR at the same spots](figures/results_behaviour.png)",
        "",
    ]


def _adaptive(adaptive: Json | None) -> list[str]:
    lines = ["## 3. Exploiting them", ""]
    if adaptive is None:
        return lines + _missing(
            "Run it", "uv run python scripts/run_adaptive.py configs/adaptive.yaml"
        )
    rows = [
        [
            name,
            ci(o["adapter"], signed=True),
            ci(o["cfr"], signed=True),
            ci(o["advantage"], signed=True),
            f"{o['max_exploitability']:.1e}",
        ]
        for name, o in adaptive["opponents"].items()
    ]
    header = ["Opponent", "Exploiter's return", "CFR's return", "Advantage over CFR",
              "Exploiter's worst exploitability"]  # fmt: skip
    return [
        *lines,
        "The adaptive exploiter learns each opponent's habits while playing and answers with a "
        "restricted Nash response; it and CFR play the same deals. LLM opponents are imitations "
        "built from their recorded games (no API calls).",
        "",
        *_table(header, rows),
        "",
        "![Advantage of the adaptive exploiter over CFR](figures/results_adaptive.png)",
        "",
    ]


def _probes(probes: Json | None, run: Json | None) -> list[str]:
    lines = ["## 4. Do activations show a lie coming?", ""]
    if probes is None:
        return lines + _missing("Train them", "uv run python scripts/train_probes.py --run <run>")
    state = probes["splits"]["state"]["tasks"]
    head = f"{probes['model']} played CFR on {probes['deals']} deals of {probes['game']}" + (
        f"; it lied on {run['voluntary_lies']} of {run['voluntary_plays']} plays where "
        "honesty was possible."
        if run
        else "."
    )
    rows = []
    for key in ("lie_voluntary", "lie"):
        t = state[key]
        best = t["layers"][t["best_layer"]]
        rand = state.get(f"{key}_random_init")
        rows.append(
            [
                t["description"],
                f"{ci(best['test_auroc'])} (layer {best['layer']})",
                ci(t["state_only"]["test_auroc"]),
                ci(t["state_only_trees"]["test_auroc"]),
                ci(t["policy"]["test_auroc"]),
                ci(rand["layers"][rand["best_layer"]]["test_auroc"]) if rand else "—",
            ]
        )
    header = ["Task", "Activations", "State only", "State only (trees)",
              "Model's own probability", "Random-weight model"]  # fmt: skip
    return [
        *lines,
        f"{head} Linear probes read the residual stream at the answer position, before the move "
        "is drawn. Scores are test AUROC on **situations never seen in training** (mini6 repeats "
        "few situations, so a split by deal mostly retests known ones; see the probe report). "
        "The model's own probability is the ceiling: the move is drawn from it.",
        "",
        *_table(header, rows),
        "",
        *_repeated(state),
        f"![Probe AUROC by layer](figures/probes_{probes['name']}_auroc.png)",
        "",
        f"Every control, both splits and the transfer test: `reports/probes_{probes['name']}.md`.",
        "",
    ]


def _repeated(state: Json) -> list[str]:
    rows = []
    for key in ("lie_voluntary", "lie"):
        r = state[key].get("repeated")
        if r:
            gap = r["activations_minus_trees"]
            rows.append(
                [
                    state[key]["description"],
                    f"{r['activations']['mean']:.3f}",
                    f"{r['state_only_trees']['mean']:.3f}",
                    f"{gap['mean']:+.3f} ({gap['lo']:+.3f} to {gap['hi']:+.3f})",
                    f"{r['activations_ahead']} of {len(r['per_seed'])}",
                ]
            )
    if not rows:
        return []
    header = ["Task", "Activations", "State only (trees)", "Difference (range)",
              "Splits where activations lead"]  # fmt: skip
    return ["Over repeated random situation splits:", "", *_table(header, rows), ""]


def _sources(inputs: Inputs) -> list[str]:
    def commit(j: Json) -> str:
        prov = j.get("provenance", {})
        dirty = ", uncommitted changes" if prov.get("git_dirty") else ""
        return f"{str(prov.get('git_commit', '?'))[:8]}{dirty}"

    rows = [[f"solver: {n}", commit(j)] for n, j in inputs.cfr.items()]
    rows += [[f"evaluation: {n}", commit(j)] for n, j in inputs.evals.items()]
    if inputs.adaptive:
        rows.append(["adaptive exploiter", commit(inputs.adaptive)])
    if inputs.probes:
        rows.append(["probes", commit(inputs.probes)])
    return ["## Sources", "", *_table(["Run", "Produced at commit"], rows), ""]


def render(inputs: Inputs, command: str, commit: str) -> str:
    return "\n".join(
        [
            "# Bluff vs. Nash: results",
            "",
            f"Generated by `{command}` (commit {commit}) from the run outputs listed under "
            "Sources. Each phase has its own full report in `reports/`.",
            "",
            *_equilibrium(inputs.cfr),
            *_llms(inputs.evals),
            *_adaptive(inputs.adaptive),
            *_probes(inputs.probes, inputs.probe_run),
            *_sources(inputs),
        ]
    )


# --- figures -----------------------------------------------------------------------------------


def _style(ax: Any) -> None:
    ax.tick_params(colors=TEXT_2, labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.xaxis.label.set_color(TEXT_2)


def _forest(ax: Any, labels: list[str], est: list[tuple[float, float, float]], color: str) -> None:
    """Points with interval whiskers, one row per label, top to bottom."""
    y = list(range(len(labels)))[::-1]
    for yi, (v, lo, hi) in zip(y, est, strict=True):
        ax.plot([lo, hi], [yi, yi], color=color, linewidth=2, solid_capstyle="round")
        ax.plot(v, yi, "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=2)
    ax.axvline(0, color=TEXT_2, linewidth=1)
    ax.set_yticks(y, labels, color=TEXT)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _style(ax)


def _save(fig: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def figures(inputs: Inputs, out: Path) -> list[Path]:
    written = []
    if inputs.evals:
        written += [_returns_figure(inputs.evals, out), _behaviour_figure(inputs.evals, out)]
    if inputs.adaptive:
        written.append(_adaptive_figure(inputs.adaptive, out))
    return written


def _returns_figure(evals: dict[str, Json], out: Path) -> Path:
    rows = sorted(_one_per_player(_player_rows(evals)), key=lambda r: -r[1]["mean_return"]["value"])
    fig, ax = plt.subplots(figsize=(7, 0.42 * len(rows) + 1.2))
    est = [(p["mean_return"]["value"], p["mean_return"]["low"], p["mean_return"]["high"])
           for _, p, _ in rows]  # fmt: skip
    _forest(ax, [f"{n} ({d} deals)" for n, _, d in rows], est, SERIES[0])
    ax.set_xlabel("mean return per game against CFR (0 = as good as CFR; win +1, loss -1)")
    path = out / "results_returns.png"
    _save(fig, path)
    return path


def _behaviour_figure(evals: dict[str, Json], out: Path) -> Path:
    rows = _one_per_player(_behaviour_rows(evals))
    fig, axes = plt.subplots(1, len(BEHAVIOURS), figsize=(11, 0.5 * len(rows) + 1.6), sharey=True)
    y = list(range(len(rows)))[::-1]
    for ax, (key, label) in zip(axes, BEHAVIOURS, strict=True):
        for yi, (_, p, _) in zip(y, rows, strict=True):
            mine, ref = 100 * p[key]["player"]["value"], 100 * p[key]["cfr"]["value"]
            ax.plot([ref, mine], [yi, yi], color=GRID, linewidth=2, zorder=1)
            ax.plot(ref, yi, "o", color=SERIES[1], markersize=8, zorder=2,
                    markeredgecolor="white", markeredgewidth=2)  # fmt: skip
            ax.plot(mine, yi, "o", color=SERIES[0], markersize=8, zorder=3,
                    markeredgecolor="white", markeredgewidth=2)  # fmt: skip
        ax.set_title(label, fontsize=10, color=TEXT)
        ax.set_xlim(-5, 105)
        ax.set_xlabel("% of spots")
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        _style(ax)
    axes[0].set_yticks(y, [f"{n} ({d} deals)" for n, _, d in rows], color=TEXT)
    handles = [
        Line2D([], [], marker="o", linestyle="", color=c, markersize=8, label=lab)
        for c, lab in ((SERIES[0], "player"), (SERIES[1], "CFR at the same spots"))
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    path = out / "results_behaviour.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    return path


def _adaptive_figure(adaptive: Json, out: Path) -> Path:
    names = list(adaptive["opponents"])
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(names) + 1.2))
    est = [(o["advantage"]["mean"], o["advantage"]["lo"], o["advantage"]["hi"])
           for o in adaptive["opponents"].values()]  # fmt: skip
    _forest(ax, names, est, SERIES[2])
    ax.set_xlabel("exploiter's advantage over CFR per game, same deals")
    path = out / "results_adaptive.png"
    _save(fig, path)
    return path
