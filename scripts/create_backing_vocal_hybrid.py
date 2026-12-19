#!/usr/bin/env python3

import argparse
import logging
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sound_file


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Combine several backing-vocal estimates conservatively, then "
            "add the result to a cleaned instrumental."
        )
    )
    parser.add_argument("--instrumental", required=True)
    parser.add_argument(
        "--backing-vocals",
        action="append",
        required=True,
        help="Repeat this option for every backing-vocal estimate.",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--ensemble-algorithm",
        default="min_fft",
        choices=("avg_wave", "median_wave", "min_fft"),
    )
    parser.add_argument(
        "--instrumental-gain-decibels",
        type=float,
        default=-1.0,
    )
    parser.add_argument(
        "--backing-gain-decibels",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--ending-cleanup-start-seconds",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--ending-reduction-decibels",
        type=float,
        default=-1.5,
    )
    parser.add_argument(
        "--ending-transition-seconds",
        type=float,
        default=2.0,
    )
    return parser.parse_args()


def read_stereo_audio(
    audio_path: Path,
    expected_sample_rate: int | None = None,
) -> tuple[np.ndarray, int]:
    audio, sample_rate = sound_file.read(
        audio_path,
        dtype="float32",
        always_2d=True,
    )
    if expected_sample_rate is not None and sample_rate != expected_sample_rate:
        raise ValueError(f"Sample rate mismatch for {audio_path}")
    if audio.shape[1] != 2:
        raise ValueError(f"Expected stereo audio: {audio_path}")
    return audio, sample_rate


def create_ending_cleanup_gain(
    sample_count: int,
    sample_rate: int,
    start_seconds: float | None,
    reduction_decibels: float,
    transition_seconds: float,
) -> np.ndarray:
    gain = np.ones(sample_count, dtype=np.float32)
    if start_seconds is None:
        return gain

    start_sample = max(0, int(start_seconds * sample_rate))
    if start_sample >= sample_count:
        return gain

    reduced_gain = 10.0 ** (reduction_decibels / 20.0)
    transition_sample_count = max(
        1,
        int(transition_seconds * sample_rate),
    )
    transition_end_sample = min(
        sample_count,
        start_sample + transition_sample_count,
    )
    transition_length = transition_end_sample - start_sample

    if transition_length > 0:
        transition_position = np.linspace(
            0.0,
            1.0,
            transition_length,
            endpoint=False,
            dtype=np.float32,
        )
        rounded_position = (
            0.5 - 0.5 * np.cos(np.pi * transition_position)
        )
        gain[start_sample:transition_end_sample] = (
            1.0 + (reduced_gain - 1.0) * rounded_position
        )
    gain[transition_end_sample:] = reduced_gain
    return gain


def run_ffmpeg(input_path: Path, output_path: Path) -> None:
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-i",
        str(input_path),
        "-af",
        "alimiter=limit=0.891:attack=5:release=100:level=false",
        "-codec:a",
        "libmp3lame",
        "-b:a",
        "320k",
        str(output_path),
    ]
    subprocess.run(command, check=True)


def main() -> None:
    from audio_separator.separator.ensembler import Ensembler

    arguments = parse_arguments()
    instrumental_path = Path(arguments.instrumental).expanduser().resolve()
    backing_vocal_paths = [
        Path(path).expanduser().resolve()
        for path in arguments.backing_vocals
    ]
    output_path = Path(arguments.output).expanduser().resolve()

    for audio_path in (instrumental_path, *backing_vocal_paths):
        if not audio_path.exists():
            raise FileNotFoundError(audio_path)
    if len(backing_vocal_paths) < 2:
        raise ValueError("At least two backing-vocal estimates are required")
    if output_path.exists():
        raise FileExistsError(output_path)

    instrumental_audio, sample_rate = read_stereo_audio(
        instrumental_path
    )
    backing_vocal_audio_list = []
    for backing_vocal_path in backing_vocal_paths:
        backing_vocal_audio, _ = read_stereo_audio(
            backing_vocal_path,
            sample_rate,
        )
        backing_vocal_audio_list.append(backing_vocal_audio)

    sample_count = min(
        len(instrumental_audio),
        *(len(audio) for audio in backing_vocal_audio_list),
    )
    instrumental_audio = instrumental_audio[:sample_count]
    backing_vocal_audio_list = [
        audio[:sample_count] for audio in backing_vocal_audio_list
    ]

    logger = logging.getLogger("backing-vocal-hybrid")
    ensembler = Ensembler(
        logger,
        algorithm=arguments.ensemble_algorithm,
    )
    backing_vocals = ensembler.ensemble(
        [audio.T for audio in backing_vocal_audio_list]
    ).T.astype(np.float32)

    ending_cleanup_gain = create_ending_cleanup_gain(
        sample_count,
        sample_rate,
        arguments.ending_cleanup_start_seconds,
        arguments.ending_reduction_decibels,
        arguments.ending_transition_seconds,
    )
    instrumental_gain = 10.0 ** (
        arguments.instrumental_gain_decibels / 20.0
    )
    backing_gain = 10.0 ** (
        arguments.backing_gain_decibels / 20.0
    )

    retained_backing_vocals = (
        backing_vocals
        * ending_cleanup_gain[:, np.newaxis]
        * backing_gain
    )
    mixed_audio = (
        instrumental_audio * instrumental_gain
        + retained_backing_vocals
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="backing-vocal-hybrid-"
    ) as temporary_directory:
        temporary_wave_path = (
            Path(temporary_directory) / "backing-vocal-hybrid.wav"
        )
        sound_file.write(
            temporary_wave_path,
            mixed_audio,
            sample_rate,
            subtype="FLOAT",
        )
        run_ffmpeg(temporary_wave_path, output_path)

    retained_level = 20.0 * np.log10(
        np.sqrt(np.mean(retained_backing_vocals ** 2) + 1e-12)
    )
    print("BACKING_VOCAL_HYBRID_COMPLETE")
    print(f"ensemble_algorithm={arguments.ensemble_algorithm}")
    print(f"model_count={len(backing_vocal_paths)}")
    print(f"sample_rate={sample_rate}")
    print(f"duration_seconds={sample_count / sample_rate:.3f}")
    print(f"retained_backing_level_decibels={retained_level:.2f}")
    print(f"output={output_path}")


if __name__ == "__main__":
    main()
