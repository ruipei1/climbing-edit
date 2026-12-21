"""Regression tests for footwork, catches, zoom timing and the audio prompt."""
from pathlib import Path
import unittest
from unittest.mock import patch

from apply_review import choose_effect
from raw_climb import bookend_zoom, match_framing, needs_pan, shot_path, validate
from rests import planted_rests, rope_rests, trim_rests
from test_raw_climb import pose
from transitions import continuous_ranges


class RestTests(unittest.TestCase):
    def test_shake_out_and_swapped_ankles(self):
        track = [pose(0.45) for _ in range(16)]
        for i, p in enumerate(track):
            j = p["joints"]
            j["rw"] = [0.51+i*0.003, 0.46]
            if i%2:
                j["la"], j["ra"] = j["ra"], j["la"]
        self.assertEqual(list(planted_rests(track, [0]*16, [False]*16, 1)), [(0, 16)])

    def test_keeps_steps_and_short_setups(self):
        track = [pose(0.45, step=0.025*(i//4)) for i in range(12)]
        self.assertFalse(list(planted_rests(track, [0]*12, [False]*12, 1)))
        self.assertFalse(list(planted_rests([pose(0.4)]*8, [0]*4+[1]*4, [False]*8, 1)))

    def test_trim_inside_a_long_shot_and_keep_reaction(self):
        track = [pose(0.65-i*0.02) for i in range(10)] + [pose(0.45)]*14
        track += [pose(0.43-i*0.02) for i in range(10)]
        n = len(track)
        args = ([[0, n]], [[0, n]], track, [0]*n, [False]*n, 1)
        keep, _ = trim_rests(*args, [])
        self.assertFalse(any(keep[11:22]))
        self.assertTrue(all(keep[:10]+keep[24:]))
        keep, _ = trim_rests(*args, [(14, 16)])
        self.assertTrue(all(keep))

    def test_drop_swing_and_return_to_wall(self):
        track = [pose(0.3)]*12
        for i in range(40):
            p = pose(0.48, x=0.45+0.04*(i%2))
            p["joints"].pop("lw")
            p["joints"].pop("rw")
            track.append(p)
        track += [pose(0.48)]*5 + [pose(0.48-0.01*i) for i in range(15)]
        n = len(track)
        args = (track, [0]*n, [False]*n, 1)
        self.assertEqual(list(rope_rests(*args)), [(12, 17, 50)])
        # Short gap before the fall, false motion while hanging, and the
        # repeat filter mistakenly discarding part of the first new attempt.
        keep, _ = trim_rests([[0, 8], [10, 18], [30, 36], [49, 54], [62, n]],
                             [[0, 8], [10, 18], [30, 36], [49, n]], *args, [(35, 36)])
        self.assertTrue(all(keep[:17]+keep[50:]))
        self.assertFalse(any(keep[17:34]+keep[37:50]))
        self.assertTrue(keep[35])

    def test_no_hang_during_descent_or_scene_change(self):
        track = [pose(0.3)]*8 + [pose(0.48+0.02*i) for i in range(20)]
        self.assertFalse(list(rope_rests(track, [0]*28, [False]*28, 1)))
        track = [pose(0.3)]*8 + [pose(0.48)]*20
        self.assertFalse(list(rope_rests(track, [0]*8+[1]*20, [False]*28, 1)))
        self.assertFalse(list(rope_rests(track, [0]*28, [False]*8+[True]*20, 1)))

    def test_bridge_short_tracking_loss_and_continuing_descent(self):
        track = [pose(0.45)]*8 + [None]*6 + [pose(0.46)]*8
        ranges = [[0, 8], [14, 22]]
        self.assertEqual(continuous_ranges(ranges, [0]*22, [False]*22, track), [[0, 22]])
        self.assertEqual(continuous_ranges(ranges, [0]*10+[1]*12, [False]*22, track), ranges)
        track = [pose(0.2+i*0.025) for i in range(22)]
        self.assertEqual(continuous_ranges([[0, 8], [12, 22]], [0]*22, [False]*22, track), [[0, 22]])


class ZoomTests(unittest.TestCase):
    def test_wide_hold_ease_and_return(self):
        first = dict(start=5, end=25, kind="climb", centers=[[0, 0.4, 0.7]], crop_fraction=0.6)
        landing = dict(start=25, end=34, kind="landing")
        self.assertFalse(needs_pan(first))
        bookend_zoom([first, landing])
        self.assertTrue(needs_pan(first))
        path = shot_path(first, 601, 30)
        self.assertEqual(path[:38], [[0.5, 0.5, 1]]*38)
        self.assertEqual(path[210], [0.4, 0.7])
        self.assertEqual(path[600], [0.5, 0.5, 1])
        self.assertEqual(landing["crop_fraction"], 1)
        fractions = [row[2] if len(row) == 3 else 0.6 for row in path]
        self.assertEqual(fractions[:211], sorted(fractions[:211], reverse=True))
        self.assertEqual(fractions[420:], sorted(fractions[420:]))
        self.assertLess(abs(fractions[209]-0.6), 0.00001)
        for (x, y, *_), size in zip(path, fractions):
            for c, goal in ((x, 0.4), (y, 0.7)):
                self.assertGreaterEqual(c-size/2, -1e-9)
                self.assertLessEqual(c+size/2, 1+1e-9)
                self.assertLessEqual(abs(c-goal), (size-0.6)/2+1e-9)

    def test_no_zoom_on_short_or_uncertain_shot(self):
        for duration, fraction in [(4, 0.6), (20, 1)]:
            shot = dict(kind="climb", start=0, end=duration, crop_fraction=fraction)
            bookend_zoom([shot])
            self.assertNotIn("zoom_in", shot)

    def test_same_wall_keeps_one_view_even_without_a_pose_match(self):
        track = [pose(0.7-i*0.012) for i in range(30)]
        shots = [dict(start=0, end=10, kind="climb"),
                 dict(start=16, end=30, kind="climb", transition=dict(type="cut"))]
        match_framing(shots, track, [0]*30)
        self.assertEqual(shots[0]["crop_fraction"], shots[1]["crop_fraction"])
        self.assertEqual(shots[0]["centers"][-1][1:], shots[1]["centers"][0][1:])

    def test_old_plans_and_invalid_zoom_timings(self):
        source = Path(__file__)
        shot = dict(start=0, end=10, crop_fraction=0.6, centers=[[0, 0.5, 0.6]])
        plan = dict(schema="climbing-raw-v1", duration=10, source_bytes=source.stat().st_size, shots=[shot])
        validate(plan, source, dict(duration=10))
        self.assertEqual(shot_path(shot, 20, 30), [[0.5, 0.6]]*20)
        for zoom in ([2, 1], [-1, 2], [2, 11], [3, 3], None, "wrong"):
            shot["zoom_in"] = zoom
            with self.assertRaisesRegex(ValueError, "Zoom times"):
                validate(plan, source, dict(duration=10))


class PromptTests(unittest.TestCase):
    @patch("sys.stdin.isatty", return_value=True)
    @patch("builtins.input", side_effect=["", "n", "yes"])
    def test_effect_defaults_and_flags(self, prompt, tty):
        self.assertTrue(choose_effect(None, "Reduce noise?", True))
        self.assertFalse(choose_effect(None, "Reduce noise?", True))
        self.assertTrue(choose_effect(None, "Reduce noise?", False))
        self.assertFalse(choose_effect(False, "Reduce noise?", True))
        self.assertEqual(prompt.call_count, 3)
        tty.return_value = False
        self.assertTrue(choose_effect(None, "Reduce noise?", True))
        self.assertFalse(choose_effect(None, "Reduce noise?", False))
