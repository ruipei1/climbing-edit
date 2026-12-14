"""Small synthetic wall and camera tests. No private footage or speech model required."""
import unittest

from raw_climb import (
    attempts, camera_levels, camera_path, conversations, describe, evidence,
    framing, landings, needs_pan, track_people,
)


def person(y, x=0.48, step=0, scale=1):
    def point(dx, dy):
        return [x + scale * dx, y + scale * dy]

    return {
        "quality": 0.9,
        "shirt": [0.6, 0.5, 0.4],
        "joints": {
            "root": point(0, 0), "neck": point(0, -0.033),
            "lw": point(-0.035, -0.055), "rw": point(0.03 + step, -0.055),
            "la": point(-0.033, 0.052), "ra": point(0.033, 0.052 - step),
        },
    }


def pose(*args, **kwargs):
    return describe(person(*args, **kwargs), 1, (0, 0))


class MovementTests(unittest.TestCase):
    def test_upper_return_over_same_shirt_bystander(self):
        frames = []
        for i in range(86):
            people = []
            if i < 25:
                people.append(person(0.81 - i * 0.03))
            if 48 <= i < 67:
                people.append(person(0.88, x=0.45))
            if i >= 69:
                people.append(person(0.11 + (i-69)*0.04))
            frames.append(dict(t=i, cut=False, shift=[0, 0], people=people))
        for anchor in (None, (8, 0.48, 0.57)):
            track, _, _, _ = track_people(frames, len(frames), 1, anchor)
            self.assertIsNotNone(track[24])
            self.assertTrue(all(p is None for p in track[25:69]))
            self.assertIsNotNone(track[70])

    def test_shift_of_feet_with_fixed_hips_is_activity(self):
        track = [pose(0.4, step=0 if i < 10 else 0.032) for i in range(20)]
        action, _ = evidence(track, [0]*20, [[p] for p in track], 1)
        self.assertTrue(any(action[8:12]))
        self.assertFalse(any(action[0:5] + action[15:]))

    def test_preserve_short_setups_trim_long_rest(self):
        action = [2 <= i < 6 or 12 <= i < 17 or 49 <= i < 58 for i in range(60)]
        bouts = attempts(action, [False]*60, [0]*60, [pose(0.46)]*60)
        self.assertEqual(len(bouts), 2)
        self.assertLessEqual(bouts[0][0], 2)
        self.assertGreaterEqual(bouts[0][1], 17)
        self.assertGreaterEqual(bouts[1][0] - bouts[0][1], 20)

    def test_no_bridge_across_camera_cut(self):
        track = [pose(0.4)]*20
        self.assertEqual(attempts([True]*20, [False]*20, [0]*10+[1]*10, track),
                         [[0, 10], [10, 20]])

    def test_landing_needs_an_actual_descent(self):
        ground = [False]*12 + [True]*6
        track = [pose(0.36 + 0.04*i) for i in range(12)] + [pose(0.86)]*6
        self.assertEqual(landings(track, [0]*18, ground, [(0, 4)]), [(6, 16)])
        self.assertEqual(landings([pose(0.86)]*18, [0]*18, ground, [(0, 4)]), [])


class CameraTests(unittest.TestCase):
    def test_sway_is_inside_dead_zone(self):
        fraction, centers, mode = framing([pose(0.5, 0.45+0.03*(i%2)) for i in range(25)], 0, 25)
        self.assertEqual(mode, "locked")
        self.assertGreaterEqual(fraction, 0.5)
        self.assertFalse(needs_pan(dict(crop_fraction=fraction, centers=centers)))

    def test_pan_carries_velocity_and_stays_subpixel(self):
        path = camera_path([[0, 0.5, 0.6], [5, 0.5, 0.55], [10, 0.5, 0.5]], 301, 30, 0.55)
        dy = [(a[1]-b[1])*1920 for a,b in zip(path, path[1:])]
        self.assertTrue(all(0 < d < 1 for d in dy))
        self.assertAlmostEqual(dy[149], dy[150])
        self.assertGreater(dy[150], 0.6)
        self.assertEqual(path[-1], [0.5, 0.5])

    def test_long_ascent_and_coverage(self):
        track = [pose(0.87 - 0.013*i) for i in range(60)]
        frac, centers, _ = framing(track, 0, 60)
        self.assertTrue(0.5 <= frac <= 0.67)
        path = camera_path(centers, 1800, 30, frac)
        self.assertTrue(all(a[1] >= b[1] for a,b in zip(path, path[1:])))
        for i, p in enumerate(track):
            y = path[i*30][1]
            self.assertLessEqual(y-frac/2, p["box"][1]+0.001)
            self.assertGreaterEqual(y+frac/2, p["box"][3]-0.001)

    def test_lost_track_goes_wide(self):
        track = [pose(0.38)]*20 + [None]*9 + [pose(0.24)]*20
        self.assertEqual(framing(track, 0, 49)[0], 1)


class SoundTests(unittest.TestCase):
    def test_chatter_does_not_earn_a_ground_shot(self):
        audio = dict(phrases=[], sounds=[dict(start=i, voice=1, laughter=0) for i in range(15)])
        for text in ("", "Did you see who was standing right there by the table?"):
            audio["phrases"] = [dict(start=2, end=8, text=text)]
            self.assertEqual(conversations([True]*15, audio, 15), [])
        audio["phrases"] = [dict(start=2, end=8, text="Nice move on the crux!")]
        self.assertEqual(len(conversations([True]*15, audio, 15)), 1)

    def test_reaction_time_is_relative_to_the_edit(self):
        shots = [dict(start=15, end=20, kind="climb"),
                 dict(start=80, end=87, kind="landing", reactions=[[82, 83]])]
        filt = camera_levels(shots, 30, True)
        self.assertIn("t-7.0000", filt)
        self.assertIn("8.0000+", filt)


if __name__ == "__main__":
    unittest.main()
