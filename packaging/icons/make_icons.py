#!/usr/bin/env python3
"""Draw the ld-decode-rust icon (a LaserDisc with an RF trace) at every size the
packages need: PNG 16-1024, Windows .ico, and the macOS .iconset.

    python3 packaging/icons/make_icons.py      # needs Pillow

Writes next to this script; the outputs are committed, so CI does not need
Pillow. Drawn at 1024 px and scaled down.
"""
from __future__ import annotations

import math
import os

from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
S = 1024


def lerp(a, b, t):
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(len(a)))


def draw() -> Image.Image:
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))

    # Rounded-square tile in the dark GUI palette.
    tile = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    td = ImageDraw.Draw(tile)
    td.rounded_rectangle((24, 24, S - 24, S - 24), radius=200, fill=(30, 30, 34, 255))
    td.rounded_rectangle((24, 24, S - 24, S - 24), radius=200, outline=(60, 130, 230, 255), width=14)
    img.alpha_composite(tile)

    # The disc: silver, with a faint spectral sheen in rings.
    cx, cy, r = S // 2, S // 2 - 40, 390
    disc = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    dd = ImageDraw.Draw(disc)
    for i in range(r, 0, -2):
        t = i / r
        base = lerp((236, 238, 244), (150, 156, 170), t ** 1.6)
        hue = (math.sin(t * 22.0) + 1) / 2
        sheen = lerp((120, 190, 255), (255, 170, 210), hue)
        col = lerp(base, sheen, 0.18 * (t > 0.36))
        dd.ellipse((cx - i, cy - i, cx + i, cy + i), fill=col + (255,))
    # Lead-in / program area edge and the clamp ring.
    dd.ellipse((cx - r, cy - r, cx + r, cy + r), outline=(90, 96, 110, 255), width=10)
    rc = int(r * 0.36)
    dd.ellipse((cx - rc, cy - rc, cx + rc, cy + rc), fill=(206, 210, 220, 255), outline=(120, 126, 140, 255), width=6)
    rh = int(r * 0.11)
    dd.ellipse((cx - rh, cy - rh, cx + rh, cy + rh), fill=(30, 30, 34, 255))
    img.alpha_composite(disc)

    # Light glint.
    glint = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glint)
    gd.pieslice((cx - r, cy - r, cx + r, cy + r), 200, 235, fill=(255, 255, 255, 70))
    gd.pieslice((cx - r, cy - r, cx + r, cy + r), 20, 55, fill=(255, 255, 255, 45))
    glint = glint.filter(ImageFilter.GaussianBlur(10))
    img.alpha_composite(glint)

    # RF trace across the lower edge: an FM burst in the accent colour.
    trace = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    tr = ImageDraw.Draw(trace)
    x0, x1, y = 120, S - 120, S - 165
    pts = []
    for k in range(0, 801):
        u = k / 800
        x = x0 + (x1 - x0) * u
        env = math.sin(math.pi * u) ** 0.6
        freq = 9 + 7 * u
        pts.append((x, y + 62 * env * math.sin(2 * math.pi * freq * u)))
    tr.rounded_rectangle((70, y - 100, S - 70, y + 100), radius=60, fill=(30, 30, 34, 235))
    tr.line(pts, fill=(80, 200, 120, 255), width=22, joint="curve")
    img.alpha_composite(trace)
    return img


def main() -> None:
    big = draw()
    sizes = [16, 24, 32, 48, 64, 128, 256, 512, 1024]
    scaled = {s: big.resize((s, s), Image.LANCZOS) for s in sizes}
    scaled[256].save(os.path.join(HERE, "ld-decode-rust.png"))
    scaled[1024].save(os.path.join(HERE, "ld-decode-rust-1024.png"))
    scaled[256].save(
        os.path.join(HERE, "ld-decode-rust.ico"),
        sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)],
    )
    iconset = os.path.join(HERE, "ld-decode-rust.iconset")
    os.makedirs(iconset, exist_ok=True)
    for base in (16, 32, 128, 256, 512):
        scaled[base].save(os.path.join(iconset, f"icon_{base}x{base}.png"))
        scaled[base * 2].save(os.path.join(iconset, f"icon_{base}x{base}@2x.png"))
    print("icons written to", HERE)


if __name__ == "__main__":
    main()
