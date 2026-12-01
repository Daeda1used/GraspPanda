"""Draw the social card: 1280 × 640, the logo and wordmark, the tagline, a description and the hero.

    python -m tools.make_social_card            # requires cairosvg and fontTools
    python -m tools.make_social_card --check    # exit 1 if a picture is stale

writes ``resources/social-preview.png`` (the social preview of the repository, uploaded under
Settings → Social preview) and the same file as ``docs/assets/social-card.png``, the
``og:image`` of every page of the documentation. Inputs: ``resources/logo.svg``,
``resources/hero.webp`` (``tools/make_hero.py``) and the fonts of ``docs/assets/fonts``. The
tagline is :data:`tools.make_brand_assets.TAGLINE`.

Each picture stores the SHA-256 of its texts and inputs in the PNG text chunk ``Data-SHA256``.
``--check`` compares that value with the repository and requires Pillow only.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.make_brand_assets import TAGLINE  # noqa: E402

OUT = REPO / "resources" / "social-preview.png"
SITE_COPY = REPO / "docs" / "assets" / "social-card.png"
LOGO = REPO / "resources" / "logo.svg"
HERO = REPO / "resources" / "hero.webp"
FONTS = REPO / "docs" / "assets" / "fonts"
SIZE = (1280, 640)
INK, MUTED, GREEN, PAPER = (31, 35, 40), (89, 99, 110), (45, 164, 78), (255, 255, 255)
WORDMARK = ("Grasp", "Panda")
HEADLINE = TAGLINE
DESCRIPTION = (
    "A PyTorch library for 6-DoF grasp detection in clutter, a model zoo, "
    "and reproductions of published methods."
)
ADDRESS = "github.com/Daeda1used/GraspPanda"
DIGEST = "Data-SHA256"  # PNG text chunk that holds :func:`digest`

#: Layout in pixels.
LEFT = 72  # left edge of the text
COLUMN = 500  # width of the text
LOCKUP = (LEFT - 12, 64, 104)  # left, top and size of the logo: its ears begin at LEFT
HEAD, HEAD_LEAD = 46, 56  # size and line height of the tagline
BODY, BODY_LEAD = 22, 32  # size and line height of the description
#: Cuts of the fonts: file and the values of its axes.
CUTS = {
    "wordmark": ("Inter.var.woff2", {"opsz": 14, "wght": 700}),
    "headline": ("Inter.var.woff2", {"opsz": 32, "wght": 700}),
    "regular": ("Inter.var.woff2", {"opsz": 22, "wght": 400}),
    "mono": ("JetBrainsMono.var.woff2", {"wght": 400}),
}


def digest() -> str:
    """SHA-256 of the texts, the layout and the input files of the card."""
    files = [hashlib.sha256(path.read_bytes()).hexdigest() for path in (LOGO, HERO)]
    layout = [SIZE, LEFT, COLUMN, LOCKUP, HEAD, HEAD_LEAD, BODY, BODY_LEAD]
    texts = [WORDMARK, HEADLINE, DESCRIPTION, ADDRESS]
    return hashlib.sha256(json.dumps([texts, layout, files]).encode("utf-8")).hexdigest()


def stale() -> list[Path]:
    """Pictures that are missing or were drawn from other texts or inputs."""
    want, found = digest(), []
    for path in (OUT, SITE_COPY):
        if not path.is_file():
            found.append(path)
            continue
        with Image.open(path) as image:
            if image.text.get(DIGEST) != want:
                found.append(path)
    return found


def faces(folder: Path) -> dict[str, Path]:
    """Static instances of the :data:`CUTS`, written to ``folder``."""
    from fontTools.ttLib import TTFont
    from fontTools.varLib import instancer

    paths = {}
    for cut, (source, axes) in CUTS.items():
        font = instancer.instantiateVariableFont(TTFont(FONTS / source), axes)
        font.flavor = None
        paths[cut] = folder / f"{cut}.ttf"
        font.save(paths[cut])
    return paths


def wrap(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont, width: int
) -> list[str]:
    """``text`` on the fewest lines no wider than ``width``."""
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=font) <= width or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    return [*lines, line]


def card(paths: dict[str, Path]) -> Image.Image:
    import cairosvg

    canvas = Image.new("RGBA", SIZE, (*PAPER, 255))
    draw = ImageDraw.Draw(canvas)

    # hero: the right half, centered between the top and the bar
    hero = Image.open(HERO).convert("RGBA")
    width = 760
    hero = hero.resize((width, width * hero.height // hero.width), Image.LANCZOS)
    canvas.alpha_composite(hero, (SIZE[0] - width + 12, (SIZE[1] - 8 - hero.height) // 2 + 28))

    # lockup: the logo and the wordmark, in the proportions of the banner
    x, y, size = LOCKUP
    logo = cairosvg.svg2png(url=str(LOGO), output_width=size, output_height=size)
    canvas.alpha_composite(Image.open(io.BytesIO(logo)).convert("RGBA"), (x, y))
    wordmark = ImageFont.truetype(str(paths["wordmark"]), round(size * 112 / 256))
    at = x + size * 284 / 256
    baseline = y + size * 164 / 256
    for part, color in zip(WORDMARK, (GREEN, INK)):
        for letter in part:
            draw.text((at, baseline), letter, font=wordmark, fill=color, anchor="ls")
            at += draw.textlength(letter, font=wordmark) - size * 4 / 256

    # tagline and description
    headline = ImageFont.truetype(str(paths["headline"]), HEAD)
    regular = ImageFont.truetype(str(paths["regular"]), BODY)
    y = 252
    for line in wrap(draw, HEADLINE, headline, COLUMN):
        draw.text((LEFT, y), line, font=headline, fill=INK, anchor="ls")
        y += HEAD_LEAD
    y += 2
    for line in wrap(draw, DESCRIPTION, regular, COLUMN):
        draw.text((LEFT, y), line, font=regular, fill=MUTED, anchor="ls")
        y += BODY_LEAD

    # address and the bar in the green of the logo
    mono = ImageFont.truetype(str(paths["mono"]), 19)
    draw.text((LEFT, SIZE[1] - 56), ADDRESS, font=mono, fill=MUTED, anchor="ls")
    draw.rectangle([0, SIZE[1] - 8, SIZE[0], SIZE[1]], fill=GREEN)
    if y - BODY_LEAD > SIZE[1] - 56 - 34:
        raise SystemExit("the description reaches the address; shorten it")
    return canvas.convert("RGB")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="exit 1 if a picture is stale")
    args = parser.parse_args(argv)
    if args.check:
        found = stale()
        for path in found:
            print(f"stale: {path.relative_to(REPO)}; run `python -m tools.make_social_card`")
        return 1 if found else 0
    with tempfile.TemporaryDirectory() as folder:
        image = card(faces(Path(folder)))
    chunks = PngImagePlugin.PngInfo()
    chunks.add_text(DIGEST, digest())
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True, pnginfo=chunks)
    for path in (OUT, SITE_COPY):
        path.write_bytes(buffer.getvalue())
    print(
        f"wrote {OUT.relative_to(REPO)} and {SITE_COPY.relative_to(REPO)} "
        f"({len(buffer.getvalue()) // 1024} KB)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
