"""Check the form artwork's ReportLab canvas contract."""

import unittest
from unittest.mock import Mock, call

from hwgen.form_emblem import draw_almond_branch


class FormEmblemTests(unittest.TestCase):
    def test_draws_a_branch_two_leaves_and_an_almond(self):
        canvas = Mock()
        branch, left, right, almond = (Mock() for _ in range(4))
        canvas.beginPath.side_effect = [branch, left, right, almond]
        ink = object()

        draw_almond_branch(canvas, 12, 28, 72, color=ink)

        self.assertEqual(canvas.method_calls[0], call.saveState())
        self.assertEqual(canvas.method_calls[-1], call.restoreState())
        canvas.translate.assert_called_once_with(12, 28)
        canvas.scale.assert_called_once_with(2, 2)
        canvas.setFillColor.assert_called_once_with(ink)
        canvas.setStrokeColor.assert_called_once_with(ink)
        self.assertEqual(canvas.drawPath.call_args_list, [
            call(branch), call(left, fill=1, stroke=0),
            call(right, fill=1, stroke=0), call(almond, fill=0, stroke=1),
        ])
        almond.close.assert_called_once_with()

    def test_restores_the_canvas_if_drawing_fails(self):
        canvas = Mock()
        canvas.drawPath.side_effect = RuntimeError("drawing failed")
        with self.assertRaisesRegex(RuntimeError, "drawing failed"):
            draw_almond_branch(canvas, 0, 0, color=object())
        canvas.restoreState.assert_called_once_with()
