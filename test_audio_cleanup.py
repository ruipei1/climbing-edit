"""Regression checks for noise detection, low voices, and sample alignment."""

from array import array
import math
from pathlib import Path
import random
import tempfile
import unittest
import wave

from apply_review import binary
from audio_cleanup import _pcm_region, clean_audio


class CameraAudioTest(unittest.TestCase):
    rate = 48000

    def process(self, samples):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            source = work / "input.wav"
            with wave.open(str(source), "wb") as writer:
                writer.setparams((1, 2, self.rate, 0, "NONE", "uncompressed"))
                writer.writeframes(array("h", (round(x * 32767) for x in samples)).tobytes())
            args = clean_audio([binary("ffmpeg"), "-i", str(source)], work, channels=1)
            if args is None:
                return None
            result = Path(args[-1])
            offset, frames = _pcm_region(result, 1)
            self.assertEqual(frames, len(samples))
            data = array("f")
            with result.open("rb") as audio:
                audio.seek(offset)
                data.fromfile(audio, frames)
            return data

    def test_deep_voiced_harmonics_are_not_wind(self):
        wave_period = [
            sum(0.1 * math.sin(2 * math.pi * h * t / 480) / h for h in range(1, 12)) for t in range(480)
        ]
        self.assertIsNone(self.process(wave_period * 300))

    def test_rumble_followed_by_clear_sound(self):
        tone = [0.2 * math.sin(2 * math.pi * t / 800) for t in range(800)]
        clear = [0.12 * math.sin(2 * math.pi * t / 40) for t in range(40)]
        # An odd sample count catches partial final windows; a pulse checks alignment.
        samples = tone * 180 + clear * 3600 + [0.0] * 500
        samples[-97] = 0.37
        result = self.process(samples)
        self.assertIsNotNone(result)
        self.assertLess(max(map(abs, result[self.rate : 2 * self.rate])), 0.06)
        self.assertLess(max(abs(a - b) for a, b in zip(result[-4000:], samples[-4000:])), 0.0001)

    def test_steady_hiss_is_reduced(self):
        rng = random.Random(235)
        samples = [rng.uniform(-0.055, 0.055) for _ in range(2 * self.rate)]
        result = self.process(samples)
        self.assertIsNotNone(result)
        self.assertLess(sum(x * x for x in result), 0.45 * sum(x * x for x in samples))


if __name__ == "__main__":
    unittest.main()
