#!/usr/bin/env python3

import unittest

import numpy as np

import create_backing_vocal_hybrid


class BackingVocalHybridTests(unittest.TestCase):
    def test_ending_cleanup_preserves_start_and_reduces_end(self):
        sample_rate = 100
        gain = create_backing_vocal_hybrid.create_ending_cleanup_gain(
            sample_count=1000,
            sample_rate=sample_rate,
            start_seconds=5.0,
            reduction_decibels=-6.0,
            transition_seconds=1.0,
        )

        self.assertTrue(np.allclose(gain[:500], 1.0))
        self.assertGreater(float(gain[525]), float(gain[575]))
        self.assertAlmostEqual(
            float(gain[-1]),
            10.0 ** (-6.0 / 20.0),
            places=5,
        )

    def test_cleanup_can_be_disabled(self):
        gain = create_backing_vocal_hybrid.create_ending_cleanup_gain(
            sample_count=100,
            sample_rate=10,
            start_seconds=None,
            reduction_decibels=-6.0,
            transition_seconds=1.0,
        )

        self.assertTrue(np.allclose(gain, 1.0))


if __name__ == "__main__":
    unittest.main()
