"""Palette, fonts and text-fitting helpers shared by the film renderer."""

from __future__ import annotations

import colorsys
import math
import os
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT_DIR = Path(os.environ.get("GIT_HISTORY_VIDEO_FONT_DIR", "C:/Windows/Fonts"))
_FONT_DIRS = [
    FONT_DIR,
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
    Path.home() / ".local/share/fonts",
    Path("/System/Library/Fonts"),
    Path("/Library/Fonts"),
]
# Logical font name -> graceful fallbacks for non-Windows hosts.  The shipped
# look is tuned for Microsoft YaHei + Bahnschrift + Consolas, but the tool
# still works (with different metrics) anywhere a CJK-capable font exists.
_FONT_FALLBACKS = {
    "msyh.ttc": ["NotoSansCJK-Regular.ttc", "NotoSansCJKsc-Regular.otf", "wqy-microhei.ttc", "DejaVuSans.ttf"],
    "msyhbd.ttc": ["NotoSansCJK-Bold.ttc", "NotoSansCJKsc-Bold.otf", "DejaVuSans-Bold.ttf"],
    "consola.ttf": ["DejaVuSansMono.ttf", "LiberationMono-Regular.ttf"],
    "consolab.ttf": ["DejaVuSansMono-Bold.ttf", "LiberationMono-Bold.ttf"],
    "bahnschrift.ttf": ["DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf"],
    "segoeui.ttf": ["DejaVuSans.ttf", "LiberationSans-Regular.ttf"],
}

INK = (11, 18, 32)
INK_DEEP = (8, 13, 23)
PAPER = (239, 244, 249)
PAPER_SOFT = (213, 224, 236)
MUTED = (130, 151, 174)
DIM = (83, 103, 126)
RULE = (38, 55, 75)
ACCENT_WARM = (255, 210, 138)
ACCENT_CYAN = (92, 211, 255)
ACCENT_CORAL = (255, 121, 98)

# Hand-tuned categorical colours for the most frequent authors.  Hues are
# ordered so that the most common names remain easy to tell apart in a legend.
TOP_COLOURS = [
    "#58D7FF", "#FFC857", "#B59BFF", "#5DE0A2", "#FF7FB6", "#FF9D5C", "#D4E35A", "#7EAAFF",
    "#FF8775", "#48D7C8", "#E993FF", "#F5D55B", "#8DE878", "#FF9178", "#73BCFF", "#F587E8",
    "#A8C8FF", "#FFAF5C", "#7AF2D0", "#C0FF8A", "#FF9CCF", "#B8A1FF", "#6BD9F5", "#F8D889",
    "#FBBF77", "#8CCBFF", "#D2B5FF", "#72E6C1", "#FFB199", "#E6EE77", "#A0F0FF", "#F5A3C7",
]


def _srgb(linear: float) -> int:
    linear = min(1.0, max(0.0, linear))
    if linear <= 0.0031308:
        val = 12.92 * linear
    else:
        val = 1.055 * (linear ** (1.0 / 2.4)) - 0.055
    return int(round(min(1.0, max(0.0, val)) * 255.0))


def oklch_to_rgb(L: float, C: float, h_deg: float) -> tuple[int, int, int]:
    """OKLCH -> sRGB, gracefully clipping to gamut."""
    h = math.radians(h_deg)
    a, b = C * math.cos(h), C * math.sin(h)
    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b
    l, m, s = l_**3, m_**3, s_**3
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    bl = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return _srgb(r), _srgb(g), _srgb(bl)


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#%02X%02X%02X" % rgb


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def build_palette(authors: list[dict]) -> dict[str, tuple[int, int, int]]:
    """Unique, luminous colours for every canonical author."""
    palette: dict[str, tuple[int, int, int]] = {}
    used = set()
    for i, author in enumerate(authors):
        aid = author["id"]
        if i < len(TOP_COLOURS):
            rgb = hex_to_rgb(TOP_COLOURS[i])
        else:
            # Golden-angle hues + alternating lightness for a long, well-mixed tail.
            k = i - len(TOP_COLOURS)
            tries = 0
            while True:
                hue = (17.0 + i * 137.508 + tries * 19.37) % 360.0
                L = 0.74 + 0.055 * ((k + tries) % 3 - 1)
                C = 0.105 + 0.028 * ((k // 3 + tries) % 3)
                rgb = oklch_to_rgb(L, C, hue)
                if rgb not in used:
                    break
                tries += 1
        used.add(rgb)
        palette[aid] = rgb
    return palette


@lru_cache(maxsize=32)
def _resolve_font_file(name: str) -> str:
    candidates = [name, *_FONT_FALLBACKS.get(name, [])]
    for candidate in candidates:
        for directory in _FONT_DIRS:
            p = directory / candidate
            if p.is_file():
                return str(p)
        for directory in _FONT_DIRS:
            if not directory.is_dir():
                continue
            try:
                hit = next(directory.rglob(candidate), None)
            except OSError:
                hit = None
            if hit is not None:
                return str(hit)
    return name  # let Pillow raise its normal descriptive error


@lru_cache(maxsize=128)
def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(_resolve_font_file(name), size=size)


def clean_text(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    out = []
    for ch in s:
        cp = ord(ch)
        # Avoid unsupported emoji/control glyphs in the chosen text fonts.
        if cp >= 0x1F000 or 0xFE00 <= cp <= 0xFE0F or cp == 0x200D:
            continue
        if unicodedata.category(ch).startswith("C"):
            continue
        out.append(ch)
    return re.sub(r"\s+", " ", "".join(out)).strip()


def fit_text(text: str, fnt: ImageFont.FreeTypeFont, max_width: float) -> str:
    """Single-line, measured pixel truncation with an ellipsis."""
    text = clean_text(text)
    if fnt.getlength(text) <= max_width:
        return text
    ellipsis = "…"
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        candidate = text[:mid].rstrip() + ellipsis
        if fnt.getlength(candidate) <= max_width:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + ellipsis


def fit_font_size(text: str, name: str, max_size: int, min_size: int, max_width: float):
    """Return the largest font <= max_size that fits the string in max_width."""
    for size in range(max_size, min_size - 1, -1):
        fnt = font(name, size)
        if fnt.getlength(text) <= max_width:
            return fnt
    return font(name, min_size)


def make_palette_card(palette: dict[str, tuple[int, int, int]], authors: list[dict], out_path: Path) -> None:
    """A quick visual proof sheet for the categorical palette."""
    cw, ch = 420, 34
    cols = 3
    rows = math.ceil(len(authors) / cols)
    im = Image.new("RGB", (cols * cw + 40, rows * ch + 110), INK)
    d = ImageDraw.Draw(im)
    d.text((22, 16), "AUTHOR PALETTE / OKLCH", font=font("consolab.ttf", 20), fill=PAPER)
    for i, a in enumerate(authors):
        x = 20 + (i // rows) * cw
        y = 70 + (i % rows) * ch
        rgb = palette[a["id"]]
        d.ellipse((x, y + 7, x + 14, y + 21), fill=rgb)
        d.text((x + 24, y + 1), f"{a['id']}  {a['name']}", font=font("msyh.ttc", 17), fill=PAPER_SOFT)
        sw = rgb_to_hex(rgb)
        d.text((x + cw - 82, y + 4), sw, font=font("consola.ttf", 13), fill=MUTED)
    im.save(out_path)
