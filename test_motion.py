"""Motion matching, fallback and frame-clock tests with no private media."""
import unittest
from pathlib import Path

from raw_climb import validate
from test_raw_climb import pose
from transitions import match_cuts, motion_handles, movement_score, refine_match, timeline


class MotionTests(unittest.TestCase):
    def test_reverse_motion_costs_more_at_identical_center(self):
        a = [bytes([n]) for n in (10, 15, 20, 25, 30)]
        self.assertEqual(movement_score(a, a)(2, 2), 0)
        self.assertGreater(movement_score(a, a[::-1])(2, 2), 0)

    def test_region_of_moving_hand_matters(self):
        # Same RMS for a local jump of 60 in one tile and a jump of 10
        # across 36 tiles. The local change is more conspicuous.
        base = [bytes(48*80)]*5
        arm = [bytes((60 if i//48 < 8 and i%48 < 8 else 0) for i in range(48*80))]*5
        flat = [bytes([10])*(48*48)+bytes(48*32)]*5
        self.assertGreater(movement_score(base, arm)(2, 2), movement_score(base, flat)(2, 2))

    def test_preserve_short_mismatch_but_do_not_restore_an_attempt(self):
        def read(t, fraction, center, count):
            return [bytes([15 if t < 10 else 120])]*count

        track = [pose(0.4)]*40
        def choose(start):
            return refine_match(read, track, list(range(40)), (8, start), 1, 8, start, smooth=True)

        self.assertIsNone(choose(14))
        self.assertEqual(choose(25)[2], 0)
        track[11] = None
        self.assertEqual(choose(14)[2], 0)

    def test_wide_view_catches_another_person_crossing(self):
        def read(t, fraction, center, count):
            value = 80 if fraction == 1 and t > 10 else 10
            return [bytes([value])]*count
        track = [pose(0.4)]*30
        result = refine_match(read, track, list(range(30)), (8, 14), 1, 8, 14, smooth=True)
        self.assertIsNone(result)

    def test_identical_images_do_not_need_flow(self):
        def read(t, fraction, center, count):
            return [bytes([12])]*count
        result = refine_match(read, [pose(0.4)]*30, list(range(30)), (8, 16), 1, 8, 16, smooth=True)
        self.assertEqual(result[2], 0)
        self.assertAlmostEqual(result[0], 8)
        self.assertAlmostEqual(result[1], 16)

    def test_planner_keeps_action_or_marks_both_sides_for_motion(self):
        rows = [[0, 6, "climb"], [10, 15, "climb"], [20, 26, "climb"]]
        def decide(track, times, pair, aspect, end, start):
            return None if end == 6 else (15.2, 19.8, 0.3)
        joins = match_cuts(rows, [pose(0.5)]*30, [0]*30, [], 1, decide)
        self.assertEqual(rows[0][1], rows[1][0])
        self.assertIsNone(joins[1])
        self.assertEqual(joins[2], dict(type="match", motion=0.3, video=0, audio=1.0))

    def test_opposite_handles_meet_on_rounded_video_clock(self):
        shots = [dict(start=2, end=4.011),
                 dict(start=7, end=10, transition=dict(type="match", video=0, audio=1, motion=0.4))]
        timing = timeline(shots, 30)
        a, b = motion_handles(shots, timing, 30)
        self.assertEqual(a, [dict(start=54, count=6, other=6.8, incoming=False)])
        self.assertEqual(b, [dict(start=0, count=6, other=4.0, incoming=True)])
        self.assertEqual(timing[1].end, 150)
        self.assertEqual(timing[1].crossfade, 48000)
        del shots[1]["transition"]["motion"]
        self.assertEqual(motion_handles(shots, timing, 30), [[], []])

    def test_short_shot_handles_never_overlap(self):
        join = dict(type="match", motion=0.6, video=0, audio=1)
        shots = [dict(start=0, end=1), dict(start=2, end=2.2, transition=join),
                 dict(start=4, end=6, transition=join)]
        handles = motion_handles(shots, timeline(shots, 30), 30)
        self.assertEqual([p["start"] for p in handles[1]], [0, 3])
        self.assertEqual([p["count"] for p in handles[1]], [3, 3])

    def test_invalid_or_incompatible_motion_durations(self):
        src = Path(__file__)
        common = dict(crop_fraction=0.7, centers=[[0, 0.5, 0.5]])
        join = dict(type="match", video=0, audio=1)
        plan = dict(schema="climbing-raw-v1", source_bytes=src.stat().st_size, duration=8,
                    shots=[dict(start=0, end=2, **common),
                           dict(start=4, end=7, transition=join, **common)])
        for kind, value in [("cut", 0.4), ("match", "bad"), ("match", -0.1), ("match", 0.7)]:
            join.update(type=kind, motion=value)
            with self.assertRaisesRegex(ValueError, "motion"):
                validate(plan, src, dict(duration=8))


if __name__ == "__main__":
    unittest.main()
