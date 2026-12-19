"""Draw the logo of DynaJAX into ``docs/site/_static``: a standing wave, the two extreme positions of a string that
vibrates in its second mode, ``y = +- sin(2 pi s)``, one in the steel and one in the amber of the site.

``logo-light.svg`` and ``logo-dark.svg`` (the navigation bar of each theme), ``favicon.svg`` (thicker, readable at 16
pixels; its colours follow the theme of the browser). Run: ``python tools/site/logo.py``.
"""
import math
from pathlib import Path

STATIC = Path(__file__).resolve().parents[2] / "docs" / "site" / "_static"
#: ``--dj-steel`` and ``--dj-amber-mark`` of ``dynajax.css``, in the light and in the dark theme.
LIGHT, DARK = ("#0b5a78", "#e8743b"), ("#6cc4e4", "#f2a066")
SIZE, AMPLITUDE = 64.0, 18.0


def wave(sign: int, width: float) -> str:
    """The path of one position of the string, as cubic curves that take the slope of the sine at their ends."""
    start, span, pieces = width / 2 + 1, SIZE - width - 2, 8

    def point(k: int) -> tuple[float, float, float]:
        angle = 2 * math.pi * k / pieces
        return (start + span * k / pieces, SIZE / 2 - sign * AMPLITUDE * math.sin(angle),
                -sign * AMPLITUDE * math.cos(angle) * 2 * math.pi / span)

    x, y, slope = point(0)
    path, third = f"M{x:.2f} {y:.2f}", span / pieces / 3
    for k in range(1, pieces + 1):
        x1, y1, slope1 = point(k)
        path += (f"C{x + third:.2f} {y + slope * third:.2f} {x1 - third:.2f} {y1 - slope1 * third:.2f}"
                 f" {x1:.2f} {y1:.2f}")
        x, y, slope = x1, y1, slope1
    return path


def logo(colours: tuple[str, str], width: float, dark: tuple[str, str] | None = None) -> str:
    """The SVG text; ``dark``: the colours under a dark theme of the browser (None: the same)."""
    steel, amber = colours
    style = ("" if dark is None else "<style>@media (prefers-color-scheme: dark) "
             f"{{ .steel {{ stroke: {dark[0]}; }} .amber {{ stroke: {dark[1]}; }} }}</style>\n")
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SIZE:g} {SIZE:g}" role="img">\n'
            f"<title>DynaJAX</title>\n{style}"
            f'<g fill="none" stroke-width="{width:g}" stroke-linecap="round">\n'
            f'<path class="amber" stroke="{amber}" d="{wave(-1, width)}"/>\n'
            f'<path class="steel" stroke="{steel}" d="{wave(1, width)}"/>\n</g>\n</svg>\n')


def main() -> None:
    (STATIC / "logo-light.svg").write_text(logo(LIGHT, 7.5), encoding="utf-8")
    (STATIC / "logo-dark.svg").write_text(logo(DARK, 7.5), encoding="utf-8")
    (STATIC / "favicon.svg").write_text(logo(LIGHT, 9.0, DARK), encoding="utf-8")


if __name__ == "__main__":
    main()
