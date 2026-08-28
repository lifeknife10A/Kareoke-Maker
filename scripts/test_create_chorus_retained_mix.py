#!/usr/bin/env python3

import unittest

import numpy as np

import create_chorus_retained_mix


class ChorusRetainedMixTests(unittest.TestCase):
    def test_confidence_rejects_lead_only_and_keeps_backing_vocals(self):
        sample_rate = 1000
        time_values = np.arange(4000) / sample_rate
        all_vocals = 0.5 * np.sin(2.0 * np.pi * 100.0 * time_values)

        backing_vocals = np.zeros_like(all_vocals)
        backing_vocals[:2000] = all_vocals[:2000] * 0.001
        backing_vocals[2000:] = all_vocals[2000:] * 0.7

        all_vocals_stereo = np.column_stack(
            (all_vocals, all_vocals)
        ).astype(np.float32)
        backing_vocals_stereo = np.column_stack(
            (backing_vocals, backing_vocals)
        ).astype(np.float32)

        confidence = (
            create_chorus_retained_mix.create_backing_vocal_confidence(
                all_vocals_stereo,
                backing_vocals_stereo,
                sample_rate,
            )
        )

        self.assertLess(float(np.mean(confidence[:1500])), 0.10)
        self.assertGreater(float(np.mean(confidence[2500:])), 0.90)


if __name__ == "__main__":
    unittest.main()
