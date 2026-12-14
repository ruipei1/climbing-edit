"""Exercise the default transition pass without a private movie or the speech model."""
from pathlib import Path
import struct
import tempfile
import unittest
import wave

from apply_review import binary
from audio_cleanup import _pcm_region
from raw_climb import camera_levels, plan_edit, validate
from test_raw_climb import person, pose
from transitions import continuous_ranges, match_cuts, match_rest, refine_match, render_ambience, timeline


MATCH = dict(type="match", audio=0.8, video=0)
DISSOLVE = dict(type="dissolve", audio=0.8, video=0.4)


class TransitionTests(unittest.TestCase):
    def test_default_takeoff_rest_and_descent(self):
        heights = ([0.89]*15 + [0.89-i*0.024 for i in range(25)] + [0.31]*20
                   + [0.31-i*0.012 for i in range(12)] + [0.18]*12
                   + [0.18+i*0.05 for i in range(14)] + [0.89]*10)
        frames = [dict(t=i, cut=False, shift=[0, 0], people=[person(y)])
                  for i,y in enumerate(heights)]
        sounds = [dict(start=i, end=i+1, laughter=0, voice=1) for i in range(8)]
        video = dict(width=1080, height=1920, duration=len(frames))
        audio = dict(transcript="test", phrases=[], sounds=sounds)
        args = (Path(__file__), video, frames, audio, None)
        for mode in ("classic", "updated"):
            plan = plan_edit(*args, editing=mode)
            validate(plan, args[0], video)
            self.assertTrue(plan["transitions"])
            first, second, landing = plan["shots"]
            self.assertEqual([s["kind"] for s in plan["shots"]], ["climb", "climb", "landing"])
            self.assertTrue(10 <= first["start"] <= 13)
            self.assertNotIn("transition", first)
            self.assertEqual(second["transition"], MATCH)
            self.assertEqual(first["crop_fraction"], second["crop_fraction"])
            self.assertEqual(first["centers"][-1][1:], second["centers"][0][1:])
            self.assertEqual(landing["transition"], DISSOLVE)
            self.assertLess(landing["start"], 98)
            self.assertGreater(landing["end"], 98)
        old = plan_edit(*args, transitions=False)
        self.assertEqual([s["kind"] for s in old["shots"]], ["ground", "climb", "climb"])
        self.assertFalse(any("transition" in s for s in old["shots"]))

    def test_tiny_gap_only_joins_on_same_wall(self):
        ranges = [[1, 5], [7, 12]]
        ground = [False]*12
        track = [pose(0.5)]*12
        self.assertEqual(continuous_ranges(ranges, [0]*12, ground, track), [[1, 12]])
        self.assertEqual(continuous_ranges(ranges, [0]*6+[1]*6, ground, track), ranges)
        ground[6] = True
        self.assertEqual(len(continuous_ranges(ranges, [0]*12, ground, track)), 2)

    def test_match_scores_hands_and_feet_with_fixed_hips(self):
        track = [pose(0.4)]*15 + [pose(0.4, step=0.03)]*15
        track[19] = pose(0.4)
        self.assertEqual(match_rest(track, [0]*30, list(range(30)), 10, 20, 1), (10, 19))
        self.assertIsNone(match_rest(track, [0]*15+[1]*15, list(range(30)), 10, 20, 1))

    def test_refine_looks_between_samples(self):
        def read(t, fraction, center, count):
            return [bytes([v]) for v in ([20, 55, 70] if t < 15 else [95, 70, 5])]
        end, start = refine_match(read, [pose(0.5)]*30, list(range(30)), (10, 20), 1, 10, 20)
        self.assertAlmostEqual(end, 10.2)
        self.assertAlmostEqual(start, 19.6)

    def test_uncertain_cut_and_contiguous_footage(self):
        rows = [[0, 8, "climb", ""], [20, 25, "climb", ""], [25, 30, "landing", ""]]
        joins = match_cuts(rows, [None]*30, [0]*30, [], 1)
        self.assertEqual(joins, [None, dict(type="cut", audio=0.8, video=0), None])

    def test_reaction_follows_dissolve_on_picture_clock(self):
        shots = [dict(start=2, end=7, kind="climb"),
                 dict(start=20, end=25, kind="climb", transition=MATCH),
                 dict(start=40, end=45, kind="landing", transition=DISSOLVE, reactions=[[41, 42]])]
        times = timeline(shots, 30)
        self.assertEqual([s.start for s in times], [0, 150, 288])
        self.assertEqual(times[-1].end, 438)
        self.assertIn("t-10.6000", camera_levels(shots, 30, True))
        for shot in shots:
            shot.pop("transition", None)
        self.assertEqual(timeline(shots, 30)[-1].end, 450)

    def test_short_shot_limits_dissolve(self):
        shots = [dict(start=0, end=1), dict(start=5, end=5.2, transition=DISSOLVE)]
        clock = timeline(shots, 30)[-1]
        self.assertEqual(clock.overlap, 3)
        self.assertEqual(clock.crossfade, 9600)
        self.assertEqual(clock.end, 33)

    def test_audio_blend_no_dip_or_drift(self):
        # Opposite stereo channels make both sides of each join easy to detect.
        shots = [dict(start=0, end=2, kind="climb"),
                 dict(start=4, end=6, kind="climb", transition=MATCH),
                 dict(start=8, end=10, kind="landing", transition=DISSOLVE)]
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            source = work / "audio.wav"
            with wave.open(str(source), "wb") as stream:
                stream.setparams((2, 2, 48000, 0, 'NONE', 'not compressed'))
                for left, right, length in [(8192,0,3), (0,8192,4), (8192,0,3)]:
                    stream.writeframes(struct.pack("<hh", left, right) * (length*48000))
            result = render_ambience(binary("ffmpeg"), source, shots, timeline(shots, 30), 30, work)
            offset, count = _pcm_region(result, 2)
            self.assertEqual(count, 268800)
            with result.open("rb") as f:
                for mid in (2, 3.8):
                    f.seek(offset + round(mid*48000)*8)
                    left, right = struct.unpack("<ff", f.read(8))
                    self.assertGreater(min(left, right), 0.15)
                    self.assertAlmostEqual(left, right, places=3)


if __name__ == "__main__":
    unittest.main()
