# SPDX-License-Identifier: CC0-1.0
"""Original almond-branch vector contributed by HeOCR's apps-x worker."""


def draw_almond_branch(canvas, x, y, size=37, *, color):
    """Draw the emblem in a square whose lower-left corner is (x, y) in PDF points."""
    canvas.saveState()
    try:
        canvas.translate(x, y)
        canvas.scale(size / 36, size / 36)
        canvas.setStrokeColor(color)
        canvas.setFillColor(color)
        canvas.setLineWidth(1.65)
        canvas.setLineCap(1)
        branch = canvas.beginPath()
        branch.moveTo(6, 5)
        branch.curveTo(13, 9, 19, 17, 24, 27)
        canvas.drawPath(branch)
        for start, outer, inner in (
            ((14, 13), (5, 12, 5, 16, 4, 22), (10, 21, 14, 18, 14, 13)),
            ((18, 18), (20, 25, 26, 28, 32, 25), (29, 20, 25, 17, 18, 18)),
        ):
            leaf = canvas.beginPath()
            leaf.moveTo(*start)
            leaf.curveTo(*outer)
            leaf.curveTo(*inner)
            leaf.close()
            canvas.drawPath(leaf, fill=1, stroke=0)
        almond = canvas.beginPath()
        almond.moveTo(23, 24)
        almond.curveTo(19, 28, 21, 32, 26, 34)
        almond.curveTo(29, 30, 28, 27, 23, 24)
        almond.close()
        canvas.drawPath(almond, fill=0, stroke=1)
    finally:
        canvas.restoreState()
