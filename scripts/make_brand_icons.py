"""Build the favicon / logo set from the Vecteezy dancer illustration.

Source: https://www.vecteezy.com/vector-art/73638836-indian-traditional-bharatanatyam-dancer-performing-in-beautiful-costume-with-jewelry
downloaded to tmp/vecteezy_indian-traditional-bharatanatyam-dancer-performing-in_73638836_803/ (Vecteezy Free License:
credit "Vecteezy.com" with a link, which the site footer and README do). Output: mudras/static/mudras/brand/.

Steps: make the white background transparent, keep only the dancer (drop the separate motion lines, which turn
into noise at icon sizes), crop to a square, then render the dancer alone (logo) and on an ivory tile (favicons).
Usage:  .venv/bin/python scripts/make_brand_icons.py
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "tmp/vecteezy_indian-traditional-bharatanatyam-dancer-performing-in_73638836_803/" \
            "vecteezy_indian-traditional-bharatanatyam-dancer-performing-in_73638836.jpg"
OUT = ROOT / "mudras/static/mudras/brand"
IVORY = (241, 238, 223, 255)   # the illustration's own ivory (#F1EEDF)


def dancer_rgba():
    rgb = np.asarray(Image.open(SRC).convert("RGB"))
    m = rgb.min(2).astype(np.float32)
    alpha = np.clip((245 - m) / 45, 0, 1)                     # white -> transparent, soft anti-aliased edge
    ink = (alpha > 0.2).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))  # the dancer is the largest connected shape
    body = cv2.dilate((labels == keep).astype(np.uint8), np.ones((5, 5), np.uint8))
    # Fill the dancer's interior so ivory/white details (bangles, belt, necklace) stay opaque: everything not
    # reachable from the image border through background is part of the figure.
    outside = np.zeros((body.shape[0] + 2, body.shape[1] + 2), np.uint8)
    bg = (1 - body).copy()
    cv2.floodFill(bg, outside, (0, 0), 2)
    interior = (bg != 2).astype(np.uint8)
    solid = cv2.erode(interior, np.ones((5, 5), np.uint8)).astype(bool)
    alpha = np.where(solid, 1.0, alpha * interior)
    rgba = np.dstack([rgb, (alpha * 255).astype(np.uint8)])
    ys, xs = np.where(alpha > 0.05)
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    side = int(max(x1 - x0, y1 - y0) * 1.04)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(Image.fromarray(rgba).crop((cx - side // 2, cy - side // 2, cx + side // 2, cy + side // 2)), (0, 0))
    return canvas


def tile(dancer, size, rounded=True, scale=0.9):
    big = size * 4
    t = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    d = ImageDraw.Draw(t)
    if rounded:
        d.rounded_rectangle((0, 0, big - 1, big - 1), radius=int(big * 0.22), fill=IVORY)
    else:
        d.rectangle((0, 0, big, big), fill=IVORY)
    s = int(big * scale)
    t.alpha_composite(dancer.resize((s, s), Image.LANCZOS), ((big - s) // 2, (big - s) // 2))
    return t.resize((size, size), Image.LANCZOS)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dancer = dancer_rgba()
    dancer.resize((256, 256), Image.LANCZOS).save(OUT / "logo.png")              # header logo (transparent)
    for size in (32, 192, 512):
        tile(dancer, size).save(OUT / f"favicon-{size}.png")
    tile(dancer, 180, rounded=False).save(OUT / "apple-touch-icon.png")         # iOS rounds the corners itself
    tile(dancer, 48).save(OUT / "favicon.ico", sizes=[(16, 16), (32, 32), (48, 48)])
    print("Wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
