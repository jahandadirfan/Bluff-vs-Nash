"""Join filmed frames of the brain (``film_brain.mjs``, 10 a second) into a looping GIF (D43).

uv run python scripts/make_gif.py <frames dir> docs/media/brain.gif
"""

import argparse
from pathlib import Path

from PIL import Image

BACKGROUND = (4, 6, 13)
# lie, truth, cards, claim, table, text, and the brain's surface
HUES = [
    (255, 64, 97),
    (94, 190, 255),
    (255, 179, 82),
    (168, 122, 255),
    (51, 214, 173),
    (255, 255, 255),
    (92, 120, 215),
]
SHADES = 14


def palette() -> Image.Image:
    """One palette for every frame, from the page's own colours: an automatic one drops the rare
    orange and purple."""
    table = [BACKGROUND]
    for hue in HUES:
        for shade in range(1, SHADES + 1):
            t = (shade / SHADES) ** 1.25
            mixed = (round(b + (h - b) * t) for b, h in zip(BACKGROUND, hue, strict=True))
            table.append(tuple(mixed))
    table += [BACKGROUND] * (256 - len(table))
    image = Image.new("P", (1, 1))
    image.putpalette([c for colour in table for c in colour])
    return image


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("frames", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--width", type=int, default=760)
    args = ap.parse_args()

    colours = palette()
    frames = []
    for path in sorted(args.frames.glob("*.png")):
        image = Image.open(path).convert("RGB")
        size = (args.width, round(image.height * args.width / image.width))
        small = image.resize(size, Image.Resampling.LANCZOS)
        frames.append(small.quantize(palette=colours, dither=Image.Dither.NONE))
    if not frames:
        ap.error(f"no frames in {args.frames}")
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=100, loop=0)
    print(f"wrote {args.out}: {len(frames)} frames, {args.out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
