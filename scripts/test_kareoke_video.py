#!/usr/bin/env python3

import unittest
from pathlib import Path

import kareoke_video


class KareokeVideoTests(unittest.TestCase):
    def test_windows_timing_python_uses_scripts_directory(self):
        python_path = kareoke_video.find_environment_python(
            Path("C:/project/.timing-venv"),
            operating_system_name="nt",
        )

        self.assertEqual(
            python_path.as_posix(),
            "C:/project/.timing-venv/Scripts/python.exe",
        )

    def test_windows_reserved_file_characters_are_removed(self):
        safe_name = kareoke_video.create_safe_file_name(
            'Song: A/B? <Live> | "Final"*'
        )

        for reserved_character in '<>:"/\\|?*':
            self.assertNotIn(reserved_character, safe_name)

    def test_windows_reserved_device_name_is_renamed(self):
        self.assertEqual(
            kareoke_video.create_safe_file_name("CON"),
            "CON Song",
        )

    def test_music_today_title_and_description_are_read_correctly(self):
        video_information = {
            "title": (
                "Tere Ishq mein- Rekha Bhardwaj "
                "( Album: Ishqa - Ishqa ) | Music Today"
            ),
            "description": (
                "Track: Tere Ishq mein\n\n"
                "Album: Ishqa - Ishqa\n\n"
                "Artist(s): Rekha Bhardwaj"
            ),
        }

        song_title, artist = kareoke_video.choose_song_metadata(
            video_information
        )

        self.assertEqual(song_title, "Tere Ishq mein")
        self.assertEqual(artist, "Rekha Bhardwaj")


if __name__ == "__main__":
    unittest.main()
