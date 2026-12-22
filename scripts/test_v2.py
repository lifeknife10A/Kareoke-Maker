import unittest
from types import SimpleNamespace
from unittest.mock import patch

import arrangement
import audio_export
import numpy
from mix_selection import choose, transition


class SelectionTests(unittest.TestCase):
    def setUp(self):
        random = numpy.random.default_rng(32)
        self.rate = 44100
        self.music = random.normal(0, 0.05, (self.rate, 2))
        seconds = numpy.arange(self.rate) / self.rate
        self.voice = numpy.sin(2 * numpy.pi * 440 * seconds)

    def compare(self, audio):
        candidates = [("original", self.music, 1), ("balanced", audio, 1)]
        winner, result, ratings = choose(
            self.music, self.voice, candidates, self.rate, -4
        )
        self.assertEqual(winner, "original")
        numpy.testing.assert_array_equal(result, self.music)
        return ratings

    def test_louder_copy_gets_no_bonus(self):
        ratings = self.compare(self.music * 2)
        self.assertEqual(ratings["original"]["score"], ratings["balanced"]["score"])

    def test_shifted_backing_is_rejected(self):
        ratings = self.compare(numpy.roll(self.music, 900, axis=0))
        self.assertEqual(ratings["balanced"]["reject"], "timing")

    def test_voice_leak_is_rejected(self):
        ratings = self.compare(self.music + 0.02 * self.voice[:, None])
        self.assertEqual(ratings["balanced"]["reject"], "increased vocal spill")

    def test_silence_stays_silent(self):
        silence = numpy.zeros_like(self.music)
        candidates = arrangement.alternatives(
            silence, silence, self.voice, None, 0, ([], [], [], 1), False
        )
        winner, result, ratings = choose(silence, self.voice, candidates, self.rate, -4)
        self.assertEqual(winner, "original")
        self.assertEqual(len(ratings), 5)
        self.assertFalse(result.any())

    def test_identical_overlap_keeps_level(self):
        numpy.testing.assert_allclose(
            transition(self.music, self.music), self.music, atol=1e-7
        )


class ExportTests(unittest.TestCase):
    def test_retry_reduces_gain_after_limiter(self):
        information = SimpleNamespace(channels=2, samplerate=44100, frames=44100)
        responses = [
            None,
            SimpleNamespace(stderr="Peak: -0.8 dBFS"),
            None,
            SimpleNamespace(stderr="Peak: -1.4 dBFS"),
        ]
        with (
            patch("soundfile.info", return_value=information),
            patch("audio_export.subprocess.run", side_effect=responses) as run,
        ):
            self.assertEqual(audio_export.encode("master.wav", "test.mp3"), -1.4)
            command = run.call_args_list[2].args[0]
            filters = command[command.index("-af") + 1]
            self.assertIn("latency=true,volume=-", filters)
