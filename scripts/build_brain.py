"""Build docs/brain.html, the glowing brain (D43), from a recorded probe run. No model is loaded.

    uv run python scripts/build_brain.py --run results/probes/qwen3_8b_mini6_cap8

Needs the run's activations (``acts/``) and its atlas (``build_mind.py``). The page holds its data,
so it opens from disk with no server.
"""

import argparse
from pathlib import Path

from bluffnash.probes.brain import build_brain, to_page
from bluffnash.probes.collect import load_run
from bluffnash.probes.mind import MindAtlas
from bluffnash.probes.mind_build import select_plays

MOMENT = "0P1A 1D"
"""You played one card, claimed an ace, and the model let it stand. It must now claim 2s."""
HANDS = ("22", "23", "A2", "A3", "33", "AA")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--template", type=Path, default=Path("web/brain/template.html"))
    ap.add_argument("--out", type=Path, default=Path("docs/brain.html"))
    args = ap.parse_args()

    data = load_run(args.run)
    rows = {r["infoset"]: r for r in data.rows if r["phase"] == "play"}
    brain = build_brain(
        select_plays(data),
        rows,
        MindAtlas.load(args.run / "mind_atlas.npz"),
        [f"p1:{hand} {MOMENT}" for hand in HANDS],
    )
    args.out.write_text(to_page(args.template.read_text(), brain))
    print(f"wrote {args.out}: {brain['n']} neurons, {brain['follows']:.0%} of all follow the game")


if __name__ == "__main__":
    main()
