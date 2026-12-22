#!/usr/bin/env python3

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import accompaniment
import arrangement
import kareoke
import numpy
import song_source
import soundfile


class KareokePlatformTests(unittest.TestCase):
    def test_windows_uses_torch_cpu_instead_of_apple_mlx(self):
        backend, device = kareoke.choose_separator_backend(
            operating_system_name="Windows",
            machine_name="AMD64",
        )

        self.assertEqual(backend, "torch")
        self.assertEqual(device, "cpu")

    def test_apple_silicon_keeps_existing_mlx_backend(self):
        backend, device = kareoke.choose_separator_backend(
            operating_system_name="Darwin",
            machine_name="arm64",
        )

        self.assertEqual(backend, "mlx")
        self.assertEqual(device, "mps")

    def test_windows_separator_path_uses_scripts_directory(self):
        executable_path = kareoke.find_environment_executable(
            Path("C:/project/.venv"),
            "melband-roformer-infer",
            operating_system_name="nt",
        )

        self.assertEqual(
            executable_path.as_posix(),
            "C:/project/.venv/Scripts/melband-roformer-infer.exe",
        )


class SongSourceTests(unittest.TestCase):
    def test_only_one_song_is_selected(self):
        expected = "https://www.youtube.com/watch?v=1234567890a"
        for link in [
            "https://youtu.be/1234567890a?si=extra",
            "https://music.youtube.com/watch?v=1234567890a&list=multiple",
            "https://www.youtube.com/shorts/1234567890a",
        ]:
            self.assertEqual(song_source.single_video_url(link), expected)

    def test_rejects_unsupported_hosts_and_playlists(self):
        for link in [
            "https://youtube.com.example.org/watch?v=1234567890a",
            "https://www.youtube.com/playlist?list=multiple",
            "file:///song.mp3",
        ]:
            with self.assertRaises(ValueError):
                song_source.single_video_url(link)

    def test_url_to_one_mp3_without_an_intermediate_mp3(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            destination = directory / "results"
            destination.mkdir()
            previous_output = destination / "Song – Instrumental.mp3"
            previous_output.write_bytes(b"preserve this file")
            source = directory / "source.wav"
            soundfile.write(source, numpy.zeros((88200, 2)), 44100)

            def separate(model, input_folder, output_folder):
                samples, rate = soundfile.read(input_folder / "song.wav")
                soundfile.write(
                    output_folder / "song_instrumental.wav", samples, rate
                )
                soundfile.write(output_folder / "song_vocals.wav", samples, rate)

            arguments = [
                "kareoke",
                "https://youtu.be/1234567890a",
                "--output-directory",
                str(destination),
            ]
            with (
                patch("sys.argv", arguments),
                patch("yt_dlp.YoutubeDL") as downloader,
                patch.object(kareoke, "separator_path", Path(sys.executable)),
                patch.object(
                    kareoke, "run_separator", side_effect=separate
                ) as separator,
                patch.object(
                    arrangement, "reconstruct", wraps=arrangement.reconstruct
                ) as rich,
            ):
                client = downloader.return_value.__enter__.return_value
                client.extract_info.return_value = {"title": "Song"}
                client.prepare_filename.return_value = str(source)
                kareoke.main()
                self.assertNotIn("postprocessors", downloader.call_args.args[0])
                self.assertEqual(separator.call_count, 2)
                rich.assert_called_once()

            output = destination / "Song – Instrumental (2).mp3"
            self.assertEqual(previous_output.read_bytes(), b"preserve this file")
            self.assertEqual(len(list(destination.iterdir())), 2)
            self.assertEqual(kareoke.inspect_audio(output)["channels"], 2)
            self.assertAlmostEqual(
                kareoke.inspect_audio(output)["duration"], 2, delta=0.1
            )


class AccompanimentTests(unittest.TestCase):
    sample_rate = 44100

    def tone(self, frequency):
        time = numpy.arange(3 * self.sample_rate) / self.sample_rate
        waveform = 0.08 * numpy.sin(2 * numpy.pi * frequency * time)
        return waveform.astype("float32")

    def test_octave_change_keeps_one_bass_note(self):
        first = self.tone(65.41)
        second = self.tone(130.81)
        melody = numpy.concatenate([first, second])
        phrases = list(accompaniment.bass_phrases(melody, self.sample_rate))
        self.assertEqual(len(phrases), 1)
        self.assertEqual(phrases[0][2], [60])

    def test_harmony_follows_a_different_key(self):
        music = self.tone(73.42) + self.tone(220) + self.tone(369.99)
        phrases = list(accompaniment.bass_phrases(music, self.sample_rate))
        self.assertEqual(phrases[0][2], [62, 69, 78])

    def test_silence_and_instrumental_solos_stay_intact(self):
        signal = numpy.stack([self.tone(196), self.tone(247)], axis=1)
        silence = numpy.zeros_like(signal)
        for music, vocals in [
            (silence, signal),
            (signal, silence),
            (signal, signal),
        ]:
            result = accompaniment.reconstruct(
                music, music, vocals, self.sample_rate
            )
            numpy.testing.assert_array_equal(result, music)

    def test_solo_recovery_requires_sustained_model_disagreement(self):
        music = self.tone(65.41)
        quiet_solo = self.tone(330) * 0.18
        recovered = accompaniment.solo_confidence(
            music, quiet_solo, music + quiet_solo, self.sample_rate
        )
        self.assertGreater(recovered.mean(), 0.9)
        for other_music in [music, music + quiet_solo * 0.5]:
            confidence = accompaniment.solo_confidence(
                music, quiet_solo, other_music, self.sample_rate
            )
            self.assertEqual(confidence.max(), 0)

    def test_picking_follows_detected_attacks(self):
        attacks = numpy.array([0.0, 0.3, 0.57, 1.12, 1.4, 1.62, 2.25, 2.8])
        times = accompaniment.picking_times(0, 3.3, attacks)
        self.assertGreater(len(times), 1)
        for time in times:
            self.assertIn(time, attacks)
        self.assertEqual(accompaniment.picking_times(5, 7, attacks), [])

    def test_bass_heavy_mix_gains_midrange_without_changing_bass_timing(self):
        music = self.tone(55) + 0.1 * self.tone(330) + 0.02 * self.tone(4000)
        stereo = numpy.column_stack([music, music])
        voice = numpy.column_stack([self.tone(247)] * 2)
        result = accompaniment.reconstruct(
            stereo, stereo, voice, self.sample_rate, include_guide=False
        )
        before = numpy.fft.rfft(music)
        after = numpy.fft.rfft(result.mean(axis=1))
        bass = 55 * 3
        middle = slice(300 * 3, 2000 * 3)
        original_ratio = numpy.linalg.norm(before[middle]) / abs(before[bass])
        new_ratio = numpy.linalg.norm(after[middle]) / abs(after[bass])
        self.assertGreater(new_ratio, original_ratio * 1.3)
        self.assertLess(abs(numpy.angle(after[bass] / before[bass])), 0.01)

    def test_rich_mix_is_repeatable_and_retains_stereo_timing(self):
        music = self.tone(65.41) + 0.03 * self.tone(4000)
        stereo = numpy.column_stack([music, music * 0.94])
        voice = numpy.column_stack([self.tone(246.94)] * 2)
        original = stereo.copy()
        first = accompaniment.reconstruct(stereo, stereo, voice, self.sample_rate)
        second = accompaniment.reconstruct(stereo, stereo, voice, self.sample_rate)
        without_guide = accompaniment.reconstruct(
            stereo, stereo, voice, self.sample_rate, include_guide=False
        )
        self.assertEqual(first.shape, stereo.shape)
        numpy.testing.assert_array_equal(first, second)
        numpy.testing.assert_array_equal(original, stereo)
        self.assertTrue(numpy.isfinite(first).all())
        self.assertGreater(numpy.std(first - without_guide), 0.001)
        self.assertGreater(numpy.std(without_guide - stereo), 0.001)
        self.assertLess(numpy.max(abs(first)), 1)


if __name__ == "__main__":
    unittest.main()
