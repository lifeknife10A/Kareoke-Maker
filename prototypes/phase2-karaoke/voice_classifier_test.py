#!/usr/bin/env python3

import unittest

import classify_singing_voices


class VoiceClassifierTests(unittest.TestCase):
    def create_line_result(self, role, start, end):
        return {
            "initial_role": role,
            "start": start,
            "end": end,
            "female_frame_share": 0.0,
            "male_frame_share": 0.0,
        }

    def test_duet_requires_repeated_evidence_for_both_classes(self):
        line_results = [
            self.create_line_result("female", 0.0, 3.0),
            self.create_line_result("female", 3.0, 6.0),
            self.create_line_result("male", 6.0, 9.0),
            self.create_line_result("male", 9.0, 12.0),
        ]

        is_duet, _, _ = classify_singing_voices.detect_confident_duet(
            line_results
        )

        self.assertTrue(is_duet)

    def test_one_opposite_prediction_does_not_create_a_duet(self):
        line_results = [
            self.create_line_result("female", 0.0, 4.0),
            self.create_line_result("female", 4.0, 8.0),
            self.create_line_result("male", 8.0, 12.0),
        ]

        is_duet, _, _ = classify_singing_voices.detect_confident_duet(
            line_results
        )

        self.assertFalse(is_duet)

    def test_both_voice_classes_in_one_line_are_marked_together(self):
        line_results = [
            {
                "initial_role": "uncertain",
                "female_frame_share": 0.4,
                "male_frame_share": 0.4,
            }
        ]

        classify_singing_voices.assign_duet_roles(
            line_results,
            is_duet=True,
        )

        self.assertEqual(line_results[0]["voice_role"], "together")


if __name__ == "__main__":
    unittest.main()
