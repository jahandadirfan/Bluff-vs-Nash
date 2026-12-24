"""Build the Mind Reader's atlas from a recorded probe run (D42). No model is loaded.

    uv run python scripts/build_mind.py --run results/probes/qwen3_8b_mini6_cap8

Needs the run's activations (``acts/``, kept on the machine that recorded them). Writes
<run>/mind_atlas.npz, which the web game reads.
"""

import argparse
import json
from pathlib import Path

from bluffnash.probes.collect import load_run
from bluffnash.probes.mind_build import BuildSettings, build_atlas
from bluffnash.provenance import provenance


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--probes", type=Path, help="default: the run's probes_<run name>.json")
    ap.add_argument("--folds", type=int, default=BuildSettings.folds)
    ap.add_argument("--seed", type=int, default=BuildSettings.seed)
    args = ap.parse_args()

    recorded = json.loads((args.run / "meta.json").read_text())["settings"]
    probes = args.probes or args.run / f"probes_{args.run.name}.json"
    # the layer D40 picked on validation situations, before this atlas existed
    headline = json.loads(probes.read_text())["splits"]["state"]["tasks"]["lie"]["best_layer"]
    settings = BuildSettings(folds=args.folds, seed=args.seed)
    meta = {
        "run": str(args.run),
        "recorded": recorded,
        "folds": settings.folds,
        "alpha": settings.alpha,
        "seed": settings.seed,
        "provenance": provenance(),
    }
    atlas = build_atlas(load_run(args.run), headline, settings, meta)
    out = args.run / "mind_atlas.npz"
    atlas.save(out)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB), verdict from layer {headline}")
    print(f"  option number alone: AUROC {atlas.meta['option_number_auroc']:.3f}")
    for layer in range(0, atlas.layers, 4):
        print(f"  layer {layer:2d}: AUROC {atlas.auroc[layer]:.3f} on unseen situations")


if __name__ == "__main__":
    main()
