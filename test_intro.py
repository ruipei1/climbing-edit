"""Synthetic highlight, review and replay tests. No browser or camera required."""
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from apply_review import main
from highlights import movement, parse_order, playback_shots, suggest_moments
from intro_picker import terminal_order
from raw_climb import shot_path, validate
from test_raw_climb import pose
from transitions import timeline


def example():
    source = Path(__file__)
    moments = [dict(label="Reach", peak=t, start=t-3.2, end=t+3.2, center=[0.4, 0.6],
                    crop_fraction=0.5) for t in range(5, 65, 10)]
    shot = dict(kind="climb", start=0, end=60, crop_fraction=0.5, centers=[[0, 0.4, 0.6]],
                zoom_in=[1.25, 7])
    return dict(schema="climbing-raw-v1", source=str(source), source_bytes=source.stat().st_size,
                duration=60, shots=[shot], intro=dict(moments=moments, order=[3, 6, 4]))


class HighlightTests(unittest.TestCase):
    def test_reach_with_steady_hips_and_drop(self):
        still = pose(0.5)
        reach = pose(0.5, step=0.026)
        self.assertEqual(movement(still, reach, still, 1)[1], "Reach")
        self.assertEqual(movement(still, pose(0.61), pose(0.64), 1)[1], "Drop")
        self.assertNotEqual(movement(still, pose(0.61), still, 1)[1], "Drop")

    def test_rank_only_retained_climbing_and_separate_repeated_moves(self):
        track = [pose(0.5) for _ in range(40)]
        for t in [4, 12, 21, 22, 32]:
            track[t] = pose(0.5, step=0.026)
        shots = [dict(kind="ground", start=0, end=8), dict(kind="climb", start=17, end=40)]
        moments = suggest_moments(shots, track, [0]*40, 1)
        self.assertEqual(len(moments), 2)
        self.assertAlmostEqual(moments[0]["peak"], 22, delta=1.5)
        self.assertAlmostEqual(moments[1]["peak"], 32, delta=1)
        self.assertTrue(all(17 <= m["start"] < m["peak"] < m["end"] <= 40 for m in moments))
        self.assertLessEqual(moments[0]["end"], moments[1]["start"])

    def test_no_invented_action_from_stillness_missing_tracks_or_scene_cuts(self):
        shots = [dict(kind="climb", start=0, end=12)]
        for track in [[None]*12, [pose(0.5)]*12, [pose(0.5)]*6+[pose(0.6)]*6]:
            self.assertFalse(suggest_moments(shots, track, [1]*6+[2]*6, 1))

    def test_limit_and_chronological_numbering(self):
        track = [pose(0.5, step=0.03 if i%10 == 5 else 0) for i in range(100)]
        moments = suggest_moments([dict(kind="climb", start=0, end=100)], track, [0]*100, 1)
        self.assertEqual(len(moments), 8)
        self.assertEqual(moments, sorted(moments, key=lambda m: m["peak"]))


class IntroTests(unittest.TestCase):
    def test_order_and_skip(self):
        self.assertEqual(parse_order("03, 06 04", 6), [3, 6, 4])
        for choice in ("", "  ", "skip"):
            self.assertEqual(parse_order(choice, 6), [])
        for choice in ("0", "1,01", "7", "3,,4", "-2", "1.5"):
            with self.assertRaises(ValueError):
                parse_order(choice, 6)

    def test_reprompt(self):
        with patch("builtins.input", side_effect=["3,3", "7", "6 3"]), patch("sys.stdout", io.StringIO()):
            self.assertEqual(terminal_order(6), [6, 3])

    def test_replays_in_user_order_restore_wide_shot_and_preserve_plan(self):
        plan = example()
        original = copy.deepcopy(plan)
        shots = playback_shots(plan)
        self.assertEqual([s["start"] for s in shots], [24, 54, 34, 0])
        clocks = timeline(shots, 30)
        self.assertEqual(clocks[-1].start, 180)
        self.assertEqual(clocks[-1].end, 66*30)
        self.assertEqual(clocks[-1].overlap, 12)
        self.assertEqual(clocks[-1].crossfade, 19200)
        self.assertEqual(clocks[1].crossfade, clocks[2].crossfade)
        self.assertGreater(clocks[2].crossfade, 0)
        self.assertAlmostEqual(shot_path(shots[2], clocks[2].frames, 30)[-1][-1], 1, places=3)
        self.assertEqual(shot_path(shots[3], clocks[3].frames, 30)[0], [0.5, 0.5, 1])
        self.assertEqual(plan, original)

    def test_even_short_replays_stay_in_bounds_and_respect_no_transitions(self):
        plan = example()
        plan["transitions"] = False
        plan["intro"]["order"] = [1]
        plan["intro"]["moments"][0].update(start=4, end=6.1)
        teaser, main = playback_shots(plan)
        self.assertEqual((teaser["start"], teaser["end"]), (4, 6.1))
        self.assertNotIn("zoom_out", teaser)
        self.assertNotIn("transition", main)

    def test_reject_invalid_saved_order_and_moments(self):
        for edit in ({"order": [True]}, {"order": [1, 1]}, {"order": [99]}, {"moments": [{}]}):
            plan = example()
            plan["intro"].update(edit)
            with self.assertRaises(ValueError):
                validate(plan, Path(__file__), {"duration": 60})

    def test_old_plan_and_empty_intro_preserve_original_timeline(self):
        plan = example()
        plan["intro"]["order"] = []
        self.assertEqual(playback_shots(plan), plan["shots"])
        del plan["intro"]
        validate(plan, Path(__file__), {"duration": 60})
        self.assertEqual(playback_shots(plan), plan["shots"])


class WorkflowTests(unittest.TestCase):
    def run_cli(self, args, tty=True):
        plan = example()
        plan["intro"]["order"] = []
        events = []

        def pick(*args):
            events.append("picker")
            return [6, 3]

        def finish(*args):
            events.append("finish")
            return None, False

        def render(source, plan, streams, work, picture, *args, **kwargs):
            events.append("render")
            picture.touch()
            return 1800, 60

        streams = [dict(codec_type="video", duration=60, nb_frames=1800), dict(codec_type="audio", duration=60)]
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "edit.mp4"
            saved = Path(tmp) / "saved.json"
            saved.write_text(json.dumps(example()))
            movie = Path(tmp) / "original.mov"
            movie.touch()
            plan["source_bytes"] = 0
            source = ["--use-plan", str(saved)] if "--use-plan" in args else [str(movie)]
            argv = ["apply_review.py", *source, "--output", str(target), *[a for a in args if a != "--use-plan"]]
            with patch("sys.argv", argv), patch("sys.stdin.isatty", return_value=tty), \
                    patch("sys.stdout", io.StringIO()), patch("raw_climb.probe", return_value=streams), \
                    patch("raw_climb.analyze", return_value=plan), patch("raw_climb.render_plan", render), \
                    patch("intro_picker.choose_intro", pick), patch("raw_climb.choose_finish", finish):
                main()
            self.assertEqual(json.loads(saved.read_text()), example())
            output = target.with_suffix(".json")
            edited = json.loads((output if output.exists() else saved).read_text())
            return events, edited["intro"]["order"]

    def test_new_movie_previews_first_then_prompts_and_saves(self):
        self.assertEqual(self.run_cli([]), (["picker", "finish", "render"], [6, 3]))

    def test_unattended_skip_and_explicit_order(self):
        self.assertEqual(self.run_cli([], tty=False), (["finish", "render"], []))
        self.assertEqual(self.run_cli(["--no-intro"]), (["finish", "render"], []))
        self.assertEqual(self.run_cli(["--intro-order", "2,1"]), (["finish", "render"], [2, 1]))
        self.assertEqual(self.run_cli(["--plan-only"]), ([], []))

    def test_reuse_repick_or_skip_a_saved_intro(self):
        self.assertEqual(self.run_cli(["--use-plan"]), (["finish", "render"], [3, 6, 4]))
        self.assertEqual(self.run_cli(["--use-plan", "--choose-intro"]), (["picker", "finish", "render"], [6, 3]))
        self.assertEqual(self.run_cli(["--use-plan", "--no-intro"]), (["finish", "render"], []))
