"""Generate synthetic CAPTCHA images in the style of the real ones.

Real images: 121-141 x 30, RGBA (black glyphs on transparent), one sans font,
each character slightly rotated/jittered, random speckle dots and thin dotted
lines. This renderer reproduces that so we get unlimited exact labels.

    python3 synth.py --count 20 --out /tmp/synth_sample
"""

import argparse
import os
import random
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from train_ctc import CHARSET

FONT_PATHS = [
    "/usr/share/fonts/truetype/msttcorefonts/Verdana.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/msttcorefonts/Arial.ttf",
]
HEIGHT = 30


@lru_cache(maxsize=64)
def _font(path, size):
    return ImageFont.truetype(path, size)



def render(code, rng):
    width = rng.randint(120, 142)
    font = _font(rng.choice(FONT_PATHS), rng.randint(24, 28))
    alpha = Image.new("L", (width, HEIGHT), 0)

    margin = rng.uniform(2, 5)
    advance = (width - 2 * margin) / len(code)
    cell = int(advance)
    for i, ch in enumerate(code):
        glyph = Image.new("L", (cell + 10, HEIGHT + 8), 0)
        draw = ImageDraw.Draw(glyph)
        bbox = draw.textbbox((0, 0), ch, font=font)
        gw, gh = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(
            ((cell + 10 - gw) / 2 - bbox[0], (HEIGHT + 8 - gh) / 2 - bbox[1]),
            ch, font=font, fill=255,
        )
        glyph = glyph.rotate(
            rng.uniform(-8, 8), resample=Image.BICUBIC, center=((cell + 10) / 2, (HEIGHT + 8) / 2)
        )
        x = int(margin + i * advance - 5 + rng.uniform(-1.5, 1.5))
        y = int(-4 + rng.uniform(-3, 3))
        alpha.paste(glyph, (x, y), glyph)

    mask = (np.array(alpha) > 90).astype(np.uint8) * 255

    # speckle dots
    for _ in range(rng.randint(8, 22)):
        x, y = rng.randrange(width), rng.randrange(HEIGHT)
        size = rng.choice([1, 1, 2, 2, 3])
        cv2.rectangle(mask, (x, y), (x + size, y + size), 255, -1)

    # dotted interference line
    if rng.random() < 0.7:
        y = rng.randrange(HEIGHT // 2, HEIGHT)
        x = rng.randrange(0, width // 2)
        while x < width:
            cv2.rectangle(mask, (x, y), (x + 2, y + 1), 255, -1)
            x += rng.randint(3, 6)
            y += rng.choice([-1, 0, 0, 1])

    rgba = np.zeros((HEIGHT, width, 4), np.uint8)
    rgba[:, :, 3] = mask
    return rgba


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--out", default="/tmp/synth_sample")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    os.makedirs(args.out, exist_ok=True)
    for i in range(args.count):
        code = "".join(rng.choice(CHARSET) for _ in range(6))
        cv2.imwrite(os.path.join(args.out, f"{i:05d}_{code}.png"), render(code, rng))
    print(f"wrote {args.count} images to {args.out}")


if __name__ == "__main__":
    main()
