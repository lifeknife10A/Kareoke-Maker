#!/usr/bin/env python3

import json
import tempfile
import unittest
from pathlib import Path

import prototype_karaoke


class KaraokePrototypeTests(unittest.TestCase):
    def test_windows_environment_python_uses_scripts_directory(self):
        python_path = prototype_karaoke.find_environment_python(
            Path("C:/project/.timing-venv"),
            operating_system_name="nt",
        )

        self.assertEqual(
            python_path.as_posix(),
            "C:/project/.timing-venv/Scripts/python.exe",
        )

    def test_windows_devanagari_font_candidates_include_nirmala(self):
        font_candidates = prototype_karaoke.get_font_candidates(
            use_devanagari=True,
            operating_system_name="nt",
            windows_directory="C:/Windows",
        )

        self.assertEqual(
            font_candidates[0].as_posix(),
            "C:/Windows/Fonts/NirmalaB.ttf",
        )

    def test_unknown_artist_is_not_displayed(self):
        self.assertFalse(prototype_karaoke.should_display_artist("Unknown artist"))
        self.assertFalse(prototype_karaoke.should_display_artist(""))
        self.assertTrue(prototype_karaoke.should_display_artist("Anup Jalota"))

    def test_background_is_pure_black(self):
        background = prototype_karaoke.create_background()
        self.assertEqual(background.getpixel((0, 0)), (0, 0, 0))
        self.assertEqual(background.getpixel((640, 360)), (0, 0, 0))

    def test_lyric_font_is_large_for_elders(self):
        self.assertGreaterEqual(prototype_karaoke.KARAOKE_INITIAL_FONT_SIZE, 80)
        self.assertGreaterEqual(prototype_karaoke.KARAOKE_MINIMUM_FONT_SIZE, 50)

    def test_user_timed_lyrics_are_loaded_without_whisper(self):
        timed_lyrics = [
            {"start": 10.0, "end": 14.0, "text": "Dam Dam Damru Baje"}
        ]
        with tempfile.TemporaryDirectory() as temporary_directory:
            timed_lyrics_path = Path(temporary_directory) / "lyrics.json"
            timed_lyrics_path.write_text(json.dumps(timed_lyrics), encoding="utf-8")
            karaoke_lines = prototype_karaoke.load_timed_lyrics(timed_lyrics_path)

        self.assertEqual(len(karaoke_lines), 1)
        self.assertEqual(karaoke_lines[0]["words"][0]["text"], "Dam")
        self.assertEqual(karaoke_lines[0]["start"], 10.0)
        self.assertEqual(karaoke_lines[0]["end"], 14.0)

    def test_two_line_page_stays_fixed_until_both_lines_finish(self):
        first_line = {
            "start": 27.0,
            "end": 31.0,
            "words": [{"text": "First", "start": 27.0, "end": 31.0}],
            "display_group": "chorus-page",
        }
        second_line = {
            "start": 31.0,
            "end": 35.0,
            "words": [{"text": "Second", "start": 31.0, "end": 35.0}],
            "display_group": "chorus-page",
        }
        following_line = {
            "start": 40.0,
            "end": 44.0,
            "words": [{"text": "Following", "start": 40.0, "end": 44.0}],
            "display_group": "next-page",
        }

        top_line, bottom_line = prototype_karaoke.find_display_lines(
            [first_line, second_line, following_line],
            33.0,
        )

        self.assertIs(top_line, first_line)
        self.assertIs(bottom_line, second_line)

    def test_new_page_replaces_finished_page_when_start_times_touch(self):
        previous_line = {
            "start": 22.0,
            "end": 27.0,
            "words": [{"text": "Previous", "start": 22.0, "end": 27.0}],
            "display_group": "previous-page",
        }
        next_top_line = {
            "start": 27.0,
            "end": 31.0,
            "words": [{"text": "Top", "start": 27.0, "end": 31.0}],
            "display_group": "next-page",
        }
        next_bottom_line = {
            "start": 31.0,
            "end": 35.0,
            "words": [{"text": "Bottom", "start": 31.0, "end": 35.0}],
            "display_group": "next-page",
        }

        top_line, bottom_line = prototype_karaoke.find_display_lines(
            [previous_line, next_top_line, next_bottom_line],
            28.0,
        )

        self.assertIs(top_line, next_top_line)
        self.assertIs(bottom_line, next_bottom_line)

    def test_next_page_is_visible_during_an_instrumental_gap(self):
        previous_line = {
            "start": 10.0,
            "end": 15.0,
            "words": [{"text": "Previous", "start": 10.0, "end": 15.0}],
            "display_group": "previous-page",
        }
        next_line = {
            "start": 30.0,
            "end": 35.0,
            "words": [{"text": "Next", "start": 30.0, "end": 35.0}],
            "display_group": "next-page",
        }

        top_line, bottom_line = prototype_karaoke.find_display_lines(
            [previous_line, next_line],
            20.0,
        )

        self.assertIs(top_line, next_line)
        self.assertIsNone(bottom_line)

    def test_first_page_is_visible_before_the_song_starts(self):
        first_line = {
            "start": 20.0,
            "end": 25.0,
            "words": [{"text": "First", "start": 20.0, "end": 25.0}],
            "display_group": "first-page",
        }

        top_line, bottom_line = prototype_karaoke.find_display_lines(
            [first_line],
            0.0,
        )

        self.assertIs(top_line, first_line)
        self.assertIsNone(bottom_line)

    def test_hindi_lyrics_are_romanized_to_readable_latin_text(self):
        romanized_text, lyrics_were_romanized = (
            prototype_karaoke.romanize_hindi_text(
                "[00:12.00] हम शिव शंभू बाजे"
            )
        )

        self.assertTrue(lyrics_were_romanized)
        self.assertEqual(
            romanized_text,
            "[00:12.00] Hum shiv shambhu baje",
        )

        second_romanized_text, _ = prototype_karaoke.romanize_hindi_text(
            "घंटा जाऊंगा"
        )
        self.assertEqual(second_romanized_text, "Ghanta jaunga")

        karaoke_lines = [
            {
                "start": 12.0,
                "end": 16.0,
                "words": [
                    {"text": "हम", "start": 12.0, "end": 13.0},
                    {"text": "शिव", "start": 13.0, "end": 14.0},
                    {"text": "शंभू", "start": 14.0, "end": 15.0},
                    {"text": "बाजे", "start": 15.0, "end": 16.0},
                ],
            }
        ]

        prototype_karaoke.romanize_karaoke_lines(karaoke_lines)

        self.assertEqual(
            [word["text"] for word in karaoke_lines[0]["words"]],
            ["Hum", "shiv", "shambhu", "baje"],
        )

    def test_synced_line_keeps_lrclib_start_and_end_times(self):
        timed_words = prototype_karaoke.distribute_words(
            ["Tere", "ishq", "mein"],
            [
                {"text": "Tere", "start": 2.1, "end": 2.6},
                {"text": "ishq", "start": 2.8, "end": 3.2},
                {"text": "mein", "start": 4.0, "end": 4.4},
            ],
            1.49,
            13.78,
        )

        self.assertEqual(timed_words[0]["start"], 1.49)
        self.assertEqual(timed_words[-1]["end"], 13.78)

    def test_automatic_page_contains_three_consecutive_lines(self):
        karaoke_lines = []
        for line_index in range(4):
            line_start = 10.0 + line_index * 4.0
            karaoke_lines.append(
                {
                    "start": line_start,
                    "end": line_start + 3.0,
                    "words": [
                        {
                            "text": f"Line {line_index + 1}",
                            "start": line_start,
                            "end": line_start + 3.0,
                        }
                    ],
                }
            )

        display_page = prototype_karaoke.find_display_page(
            karaoke_lines,
            15.0,
        )

        self.assertEqual(display_page, karaoke_lines[:3])

    def test_lyricsfile_preserves_explicit_line_ends_and_blank_gap(self):
        lyricsfile_text = """version: '1.0'
metadata:
  title: Test Song
  artist: Test Singer
lines:
- text: First line
  start_ms: 1000
  end_ms: 2000
- text: ''
  start_ms: 2000
  end_ms: 5000
- text: Second line
  start_ms: 5000
  end_ms: 6000
"""

        lyric_lines = prototype_karaoke.parse_lyricsfile(lyricsfile_text)
        aligned_lines, alignment_confidence = (
            prototype_karaoke.align_synced_lyrics(
                lyric_lines,
                [],
                6.0,
            )
        )

        self.assertEqual(len(lyric_lines), 2)
        self.assertEqual(aligned_lines[0]["start"], 1.0)
        self.assertEqual(aligned_lines[0]["end"], 2.0)
        self.assertEqual(aligned_lines[1]["start"], 5.0)
        self.assertEqual(aligned_lines[1]["end"], 6.0)
        self.assertEqual(alignment_confidence, 0.0)

    def test_pathological_word_timing_is_rejected_before_rendering(self):
        karaoke_lines = [
            {
                "start": 10.0,
                "end": 20.0,
                "words": [
                    {"text": "First", "start": 10.0, "end": 10.0},
                    {"text": "Second", "start": 10.0, "end": 31.0},
                ],
            }
        ]

        with self.assertRaisesRegex(
            RuntimeError,
            "unreliable word timing",
        ):
            prototype_karaoke.validate_word_timed_lines(karaoke_lines)

    def test_valid_forced_alignment_passes_timing_validation(self):
        karaoke_lines = [
            {
                "start": 10.0,
                "end": 14.0,
                "words": [
                    {"text": "First", "start": 10.1, "end": 11.2},
                    {"text": "Second", "start": 11.2, "end": 13.8},
                ],
            }
        ]

        prototype_karaoke.validate_word_timed_lines(karaoke_lines)

    def test_forced_alignment_confidence_uses_word_probabilities(self):
        karaoke_lines = [
            {
                "words": [
                    {"text": "First", "probability": 0.8},
                    {"text": "Second", "probability": 0.6},
                ]
            }
        ]

        alignment_confidence = (
            prototype_karaoke.calculate_alignment_confidence(karaoke_lines)
        )

        self.assertAlmostEqual(alignment_confidence, 0.7)

    def test_repeated_hyphen_words_become_separate_highlight_units(self):
        lyric_text = "हाए-हाए, तेरे रू-ब-रू"

        alignment_text = (
            prototype_karaoke.separate_repeated_hyphen_words(lyric_text)
        )

        self.assertEqual(alignment_text, "हाए हाए, तेरे रू-ब-रू")

    def test_yellow_highlight_progresses_consistently_through_a_word(self):
        timed_word = {
            "text": "Ishq",
            "start": 10.0,
            "end": 12.0,
        }
        sample_times = [9.0, 10.0, 10.5, 11.0, 11.5, 12.0, 13.0]
        highlight_ratios = [
            prototype_karaoke.calculate_highlight_ratio(
                timed_word,
                sample_time,
            )
            for sample_time in sample_times
        ]

        self.assertEqual(
            highlight_ratios,
            [0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0],
        )
        self.assertEqual(highlight_ratios, sorted(highlight_ratios))

    def test_solo_song_remains_yellow_even_if_model_predicts_female(self):
        karaoke_lines = [{"start": 1.0, "end": 2.0, "words": []}]
        voice_analysis = {
            "is_duet": False,
            "line_results": [{"voice_role": "female"}],
        }

        duet_was_detected = prototype_karaoke.apply_duet_voice_analysis(
            karaoke_lines,
            voice_analysis,
        )

        self.assertFalse(duet_was_detected)
        self.assertEqual(karaoke_lines[0]["voice_role"], "solo")
        self.assertEqual(
            karaoke_lines[0]["highlight_color"],
            prototype_karaoke.TOGETHER_HIGHLIGHT_COLOR,
        )

    def test_confirmed_duet_uses_requested_highlight_colors(self):
        karaoke_lines = [
            {"start": 1.0, "end": 2.0, "words": []},
            {"start": 2.0, "end": 3.0, "words": []},
            {"start": 3.0, "end": 4.0, "words": []},
        ]
        voice_analysis = {
            "is_duet": True,
            "line_results": [
                {"voice_role": "female"},
                {"voice_role": "male"},
                {"voice_role": "together"},
            ],
        }

        duet_was_detected = prototype_karaoke.apply_duet_voice_analysis(
            karaoke_lines,
            voice_analysis,
        )

        self.assertTrue(duet_was_detected)
        self.assertEqual(
            [line["highlight_color"] for line in karaoke_lines],
            [
                prototype_karaoke.FEMALE_HIGHLIGHT_COLOR,
                prototype_karaoke.MALE_HIGHLIGHT_COLOR,
                prototype_karaoke.TOGETHER_HIGHLIGHT_COLOR,
            ],
        )

    def test_ass_file_preserves_duet_voice_styles(self):
        karaoke_lines = []
        for line_index, voice_role in enumerate(
            ["female", "male", "together"]
        ):
            karaoke_lines.append(
                {
                    "start": float(line_index),
                    "end": float(line_index + 1),
                    "voice_role": voice_role,
                    "words": [
                        {
                            "text": voice_role,
                            "start": float(line_index),
                            "end": float(line_index + 1),
                        }
                    ],
                }
            )

        with tempfile.TemporaryDirectory() as temporary_directory:
            ass_path = Path(temporary_directory) / "duet.ass"
            prototype_karaoke.write_ass_file(karaoke_lines, ass_path)
            ass_text = ass_path.read_text(encoding="utf-8")

        self.assertIn(",Female,,", ass_text)
        self.assertIn(",Male,,", ass_text)
        self.assertIn(",Together,,", ass_text)

    def test_long_lyric_line_is_balanced_without_an_orphan_word(self):
        timed_words = [
            {
                "text": f"Word{word_number}",
                "start": float(word_number),
                "end": float(word_number) + 0.5,
            }
            for word_number in range(10)
        ]

        balanced_lines = (
            prototype_karaoke.split_timed_words_into_balanced_lines(
                timed_words
            )
        )

        self.assertEqual([len(line) for line in balanced_lines], [5, 5])

        long_words = [
            {
                "text": word,
                "start": float(word_index),
                "end": float(word_index) + 0.5,
            }
            for word_index, word in enumerate(
                "Tere ishq mein hamne bahut behlaaiya tanhaaiyaan".split()
            )
        ]
        character_safe_lines = (
            prototype_karaoke.split_timed_words_into_balanced_lines(
                long_words
            )
        )

        self.assertGreater(len(character_safe_lines), 1)
        self.assertTrue(
            all(
                len(" ".join(word["text"] for word in line))
                <= prototype_karaoke.MAXIMUM_CHARACTERS_PER_LINE
                for line in character_safe_lines
            )
        )


if __name__ == "__main__":
    unittest.main()
