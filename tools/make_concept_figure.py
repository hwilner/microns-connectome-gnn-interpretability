"""Render the repository concept figure as a deterministic SVG.

The concept figure explains, in one picture, what the repository does:
a trained connectome GNN is opened by two attribution backends, the
ranked wiring motifs they produce are tested by ablation, and the motifs
are compared against published wiring rules.

The figure is rendered from this script rather than stored as an opaque
binary, for two reasons.  First, the previous raster carried garbled,
overlapping labels that no reader could decode, and a caption can never
be checked against a raster.  Second, a rendered figure can be rebuilt
and compared byte for byte, so a committed figure that drifts from its
source is detectable.

The script uses the standard library only and is deterministic: the same
source always produces the same bytes, so the --check mode can compare a
committed figure against a fresh render.

Usage:
    python tools/make_concept_figure.py          # write the figure
    python tools/make_concept_figure.py --check  # verify the committed one
"""

from __future__ import annotations

import argparse
import io
import math
import os
import sys
from typing import List, Sequence, Tuple

# The figure is written next to this script's repository, in the folder
# that holds the other figures.
FIGURE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "docs",
    "figures",
)
FIGURE_NAME = "01-concept-schematic.svg"

# Canvas geometry, in user units.
CANVAS_WIDTH = 1200
CANVAS_HEIGHT = 860

# Colors of the figure, kept in one place so that the palette stays
# consistent across the boxes and the glyphs.
INK = "#22282f"
MUTED = "#5b6673"
LINE = "#3f4750"
LIGHT_FILL = "#e8eef6"
LIGHT_STROKE = "#3f4750"
DARK_FILL = "#3a3f46"
ACCENT = "#b8893c"
MUTED_FILL = "#c9d6c4"
ACCENT_FILL = "#e8d9bd"
LINK_FILL = "#d6dbe4"


def _escape(text: str) -> str:
    """Escape the characters that XML treats specially.

    Args:
        text: Raw text content of an SVG element.

    Returns:
        The text with ampersand, angle brackets and double quotes escaped.
    """
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _num(value: float) -> str:
    """Format a coordinate without a trailing ".0" for whole numbers.

    Args:
        value: The coordinate.

    Returns:
        The coordinate as a string.
    """
    if float(value).is_integer():
        return str(int(value))
    return "{:.2f}".format(value)


def _text(
    x: float,
    y: float,
    content: str,
    *,
    size: int = 17,
    fill: str = INK,
    weight: str = "normal",
    anchor: str = "middle",
    css_class: str = "",
) -> str:
    """Build one SVG text element.

    Args:
        x: Horizontal position of the text anchor.
        y: Vertical position of the text baseline.
        content: The text itself.
        size: Font size in user units.
        fill: Fill color of the glyphs.
        weight: Font weight of the glyphs.
        anchor: Text anchoring: start, middle or end.
        css_class: CSS class of the element, used by the consistency
            check to tell a box title from a box note.

    Returns:
        The SVG text element as a string.
    """
    class_attr = ' class="{}"'.format(css_class) if css_class else ""
    return (
        '<text x="{x}" y="{y}" font-family="Helvetica, Arial, sans-serif" '
        'font-size="{size}" fill="{fill}" font-weight="{weight}" '
        'text-anchor="{anchor}"{class_attr}>{content}</text>'
    ).format(
        x=_num(x),
        y=_num(y),
        size=size,
        fill=fill,
        weight=weight,
        anchor=anchor,
        class_attr=class_attr,
        content=_escape(content),
    )


def _box(
    x: float,
    y: float,
    width: float,
    height: float,
    title: str,
    note: str,
    *,
    fill: str = LIGHT_FILL,
    stroke: str = LIGHT_STROKE,
    title_fill: str = INK,
    note_fill: str = MUTED,
    radius: int = 14,
) -> List[str]:
    """Build a labeled box.

    Args:
        x: Left edge of the box.
        y: Top edge of the box.
        width: Width of the box.
        height: Height of the box.
        title: The box title, which the consistency check matches against
            the Mermaid source.
        note: The short note under the title.
        fill: Fill color of the box.
        stroke: Stroke color of the box.
        title_fill: Fill color of the title text.
        note_fill: Fill color of the note text.
        radius: Corner radius of the box.

    Returns:
        The SVG elements of the box, as strings.
    """
    parts = [
        '<rect x="{}" y="{}" width="{}" height="{}" rx="{}" fill="{}" '
        'stroke="{}" stroke-width="2"/>'.format(
            _num(x),
            _num(y),
            _num(width),
            _num(height),
            radius,
            fill,
            stroke,
        )
    ]
    parts.append(
        _text(
            x + width / 2.0,
            y + 30,
            title,
            size=18,
            fill=title_fill,
            weight="bold",
            css_class="box-title",
        )
    )
    if note:
        parts.append(
            _text(
                x + width / 2.0,
                y + 52,
                note,
                size=13,
                fill=note_fill,
                css_class="box-note",
            )
        )
    return parts


def _arrow(
    points: Sequence[Tuple[float, float]],
    *,
    dashed: bool = False,
    color: str = LINE,
) -> List[str]:
    """Build a polyline with an arrow head at its last point.

    Args:
        points: The vertices of the polyline.
        dashed: Whether the line is dashed, which marks a comparison
            rather than a data flow.
        color: Stroke color of the line.

    Returns:
        The SVG elements of the arrow, as strings.
    """
    parts = []
    vertices = " ".join(
        "{},{}".format(_num(x), _num(y)) for x, y in points
    )
    dash = ' stroke-dasharray="7 6"' if dashed else ""
    parts.append(
        '<polyline points="{}" fill="none" stroke="{}" stroke-width="2.2"{}'
        "/>".format(vertices, color, dash)
    )
    # The arrow head is drawn as an explicit path instead of a marker
    # reference, because a sanitizer that drops referenced markers would
    # leave the arrows without heads.
    (x0, y0), (x1, y1) = points[-2], points[-1]
    parts.append(_arrow_head((x1, y1), (x1 - x0, y1 - y0), color=color))
    return parts


def _arrow_head(
    tip: Tuple[float, float],
    direction: Tuple[float, float],
    *,
    size: float = 12.0,
    color: str = LINE,
) -> str:
    """Draw the head of an arrow.

    Args:
        tip: The point the arrow points at.
        direction: The direction the arrow travels in.
        size: Length of the head.
        color: Fill color of the head.

    Returns:
        The SVG path of the arrow head, as a string.
    """
    length = math.hypot(direction[0], direction[1])
    if length == 0.0:
        return ""
    ux = direction[0] / length
    uy = direction[1] / length
    base_x = tip[0] - ux * size
    base_y = tip[1] - uy * size
    left_x = base_x - uy * size * 0.42
    left_y = base_y + ux * size * 0.42
    right_x = base_x + uy * size * 0.42
    right_y = base_y - ux * size * 0.42
    return (
        '<path d="M{tx},{ty} L{lx},{ly} L{rx},{ry} Z" fill="{color}"/>'
    ).format(
        tx=_num(tip[0]),
        ty=_num(tip[1]),
        lx=_num(left_x),
        ly=_num(left_y),
        rx=_num(right_x),
        ry=_num(right_y),
        color=color,
    )


def _connectome_glyph(cx: float, cy: float) -> List[str]:
    """Draw the node-and-edge glyph of a connectome.

    Args:
        cx: Horizontal center of the glyph.
        cy: Vertical center of the glyph.

    Returns:
        The SVG elements of the glyph, as strings.
    """
    nodes = [
        (cx - 42, cy - 27),
        (cx + 3, cy - 40),
        (cx + 42, cy - 8),
        (cx - 24, cy + 21),
        (cx + 32, cy + 35),
        (cx - 3, cy - 3),
    ]
    edges = [(0, 1), (1, 2), (0, 5), (5, 2), (0, 3), (3, 5), (2, 4), (3, 4)]
    parts = []
    for start, end in edges:
        parts.append(
            '<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="{}" '
            'stroke-width="1.6"/>'.format(
                _num(nodes[start][0]),
                _num(nodes[start][1]),
                _num(nodes[end][0]),
                _num(nodes[end][1]),
                LINE,
            )
        )
    for index, (x, y) in enumerate(nodes):
        fill = ACCENT if index == 5 else "#bcd3f5"
        parts.append(
            '<circle cx="{}" cy="{}" r="8.5" fill="{}" stroke="{}" '
            'stroke-width="1.6"/>'.format(
                _num(x), _num(y), fill, LINE
            )
        )
    return parts


def _network_glyph(cx: float, cy: float) -> List[str]:
    """Draw the layered network glyph of the black-box model.

    Args:
        cx: Horizontal center of the glyph.
        cy: Vertical center of the glyph.

    Returns:
        The SVG elements of the glyph, as strings.
    """
    columns = [
        (cx - 78, cy - 34),
        (cx - 78, cy),
        (cx - 78, cy + 34),
        (cx, cy - 44),
        (cx, cy - 14),
        (cx, cy + 16),
        (cx, cy + 46),
        (cx + 78, cy - 24),
        (cx + 78, cy + 6),
        (cx + 78, cy + 36),
    ]
    parts = []
    for source in range(3):
        for target in range(3, 7):
            parts.append(
                '<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="#8a929c" '
                'stroke-width="0.9"/>'.format(
                    _num(columns[source][0]),
                    _num(columns[source][1]),
                    _num(columns[target][0]),
                    _num(columns[target][1]),
                )
            )
    for source in range(7, 10):
        for target in range(3):
            parts.append(
                '<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="#8a929c" '
                'stroke-width="0.9"/>'.format(
                    _num(columns[source][0]),
                    _num(columns[source][1]),
                    _num(columns[target][0]),
                    _num(columns[target][1]),
                )
            )
    for x, y in columns:
        parts.append(
            '<circle cx="{}" cy="{}" r="7" fill="#5a626c" stroke="#cfd6dd" '
            'stroke-width="1.4"/>'.format(_num(x), _num(y))
        )
    return parts


def _ranking_glyph(x: float, y: float) -> List[str]:
    """Draw the ranked-list glyph of the motif ranking.

    Args:
        x: Left edge of the glyph.
        y: Top edge of the glyph.

    Returns:
        The SVG elements of the glyph, as strings.
    """
    widths = [150, 108, 74, 44]
    parts = []
    for index, width in enumerate(widths):
        parts.append(
            '<rect x="{}" y="{}" width="{}" height="12" rx="3" fill="{}" '
            'fill-opacity="0.85"/>'.format(
                _num(x),
                _num(y + index * 19),
                _num(width),
                LINE if index == 0 else MUTED,
            )
        )
    return parts


def _ablation_glyph(x: float, y: float) -> List[str]:
    """Draw the bar glyph of the ablation test.

    Args:
        x: Left edge of the glyph.
        y: Top edge of the glyph.

    Returns:
        The SVG elements of the glyph, as strings.
    """
    heights = [46, 26, 11]
    parts = []
    for index, height in enumerate(heights):
        parts.append(
            '<rect x="{}" y="{}" width="26" height="{}" rx="3" fill="{}" '
            'fill-opacity="{}"/>'.format(
                _num(x + index * 36),
                _num(y + 58 - height),
                _num(height),
                ACCENT if index == 0 else MUTED,
                "0.9" if index == 0 else "0.55",
            )
        )
    parts.append(
        '<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="{}" '
        'stroke-width="1.6"/>'.format(
            _num(x - 6),
            _num(y + 58),
            _num(x + 108),
            _num(y + 58),
            LINE,
        )
    )
    return parts


def _curve_glyph(x: float, y: float) -> List[str]:
    """Draw the tuning curve of the prediction.

    Args:
        x: Left edge of the glyph.
        y: Top edge of the glyph.

    Returns:
        The SVG elements of the glyph, as strings.
    """
    points = [
        (x + index * 16, y + 40 - 26 * (index % 3) - index)
        for index in range(9)
    ]
    vertices = " ".join(
        "{},{}".format(_num(px), _num(py)) for px, py in points
    )
    return [
        '<polyline points="{}" fill="none" stroke="{}" stroke-width="2.4"/>'
        "".format(vertices, ACCENT)
    ]


def _gradient_glyph(x: float, y: float) -> List[str]:
    """Draw the fading-edge glyph of the gradient method.

    Args:
        x: Left edge of the glyph.
        y: Top edge of the glyph.

    Returns:
        The SVG elements of the glyph, as strings.
    """
    opacities = [1.0, 0.65, 0.38, 0.18]
    parts = []
    for index, opacity in enumerate(opacities):
        parts.append(
            '<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="{}" '
            'stroke-width="{}" stroke-opacity="{}"/>'.format(
                _num(x),
                _num(y + index * 17),
                _num(x + 150),
                _num(y + index * 17),
                ACCENT,
                _num(9 - index * 2),
                opacity,
            )
        )
    return parts


def _switch_glyph(x: float, y: float) -> List[str]:
    """Draw the dimmer glyph of the mask method.

    Args:
        x: Left edge of the glyph.
        y: Top edge of the glyph.

    Returns:
        The SVG elements of the glyph, as strings.
    """
    widths = [9, 6, 3]
    opacities = [1.0, 0.6, 0.3]
    parts = []
    for index, (width, opacity) in enumerate(zip(widths, opacities)):
        parts.append(
            '<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="{}" '
            'stroke-width="{}" stroke-opacity="{}"/>'.format(
                _num(x),
                _num(y + index * 20),
                _num(x + 150),
                _num(y + index * 20),
                ACCENT,
                _num(width),
                opacity,
            )
        )
    parts.append(
        '<circle cx="{}" cy="{}" r="9" fill="#ffffff" stroke="{}" '
        'stroke-width="2"/>'.format(_num(x + 78), _num(y + 20), ACCENT)
    )
    return parts


def render_svg() -> str:
    """Render the concept figure.

    Returns:
        The SVG source of the concept figure, as a string that ends with a
        newline.
    """
    parts: List[str] = []
    parts.append(
        '<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}" '
        'viewBox="0 0 {} {}" role="img" '
        'aria-label="Concept figure: a trained connectome GNN is opened by '
        'integrated gradients and a GNNExplainer-style edge mask; the ranked '
        'wiring motifs they produce are tested by ablation and compared '
        'with published wiring rules.">'.format(
            CANVAS_WIDTH, CANVAS_HEIGHT, CANVAS_WIDTH, CANVAS_HEIGHT
        )
    )
    parts.append(
        '<rect width="{}" height="{}" fill="#ffffff"/>'.format(
            CANVAS_WIDTH, CANVAS_HEIGHT
        )
    )

    # Boxes of the diagram.  The titles are the labels the Mermaid source
    # in docs/figures/concept_figure.md declares, so the two artifacts
    # describe the same diagram.
    parts.extend(
        _box(40, 30, 250, 170, "Connectome graph", "nodes and synapses")
    )
    parts.extend(
        _box(
            380,
            30,
            320,
            170,
            "Trained GNN (black box)",
            "tuning prediction",
            fill=DARK_FILL,
            stroke=LIGHT_STROKE,
            title_fill="#ffffff",
            note_fill="#cfd6dd",
        )
    )
    parts.extend(
        _box(790, 30, 250, 170, "Tuning prediction", "per-neuron tuning")
    )
    parts.extend(
        _box(60, 290, 320, 170, "Integrated gradients", "sensitivity per edge")
    )
    parts.extend(
        _box(500, 290, 320, 170, "GNNExplainer", "mask per edge")
    )
    parts.extend(
        _box(
            60,
            560,
            280,
            170,
            "Ranked wiring motifs",
            "reciprocal pairs, triplets",
            fill=MUTED_FILL,
        )
    )
    parts.extend(
        _box(
            400,
            560,
            260,
            170,
            "Ablation test",
            "does accuracy drop?",
            fill=ACCENT_FILL,
        )
    )
    parts.extend(
        _box(
            720,
            560,
            320,
            170,
            "Known wiring rules",
            "like-to-like, E/I balance",
            fill=LINK_FILL,
        )
    )

    # Glyphs that carry the content of each box.
    parts.extend(_connectome_glyph(165, 140))
    parts.extend(_network_glyph(540, 141))
    parts.extend(_curve_glyph(840, 105))
    parts.extend(_gradient_glyph(120, 360))
    parts.extend(_switch_glyph(560, 360))
    parts.extend(_ranking_glyph(90, 628))
    parts.extend(_ablation_glyph(455, 620))

    # Arrows of the diagram.
    parts.extend(_arrow([(290, 115), (380, 115)]))
    parts.extend(_arrow([(700, 115), (790, 115)]))
    parts.extend(_arrow([(480, 200), (280, 290)]))
    parts.extend(_arrow([(600, 200), (660, 290)]))
    parts.extend(_arrow([(220, 460), (160, 560)]))
    parts.extend(_arrow([(660, 460), (280, 560)]))
    parts.extend(_arrow([(340, 645), (400, 645)]))
    # The comparison runs below the boxes so that it does not cross the
    # ablation test it passes on its way.
    parts.extend(
        _arrow(
            [(200, 730), (200, 800), (880, 800), (880, 730)],
            dashed=True,
        )
    )

    parts.append(
        _text(
            540,
            786,
            "compare",
            size=13,
            fill=MUTED,
            css_class="box-note",
        )
    )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main(argv: Sequence[str]) -> int:
    """Run the renderer.

    Args:
        argv: The command-line arguments.

    Returns:
        The process exit status: 0 on success, 1 when the committed
        figure differs from a fresh render.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare the committed figure with a fresh render instead of "
        "writing it",
    )
    args = parser.parse_args(argv)

    target = os.path.join(FIGURE_DIR, FIGURE_NAME)
    rendered = render_svg()
    if args.check:
        if not os.path.exists(target):
            print("missing figure: {}".format(target))
            return 1
        with io.open(target, encoding="utf-8") as handle:
            committed = handle.read()
        if committed != rendered:
            print(
                "figure {} differs from a fresh render".format(FIGURE_NAME)
            )
            return 1
        print("figure {} matches a fresh render".format(FIGURE_NAME))
        return 0

    os.makedirs(FIGURE_DIR, exist_ok=True)
    with io.open(target, "w", encoding="utf-8") as handle:
        handle.write(rendered)
    print("wrote {}".format(target))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
