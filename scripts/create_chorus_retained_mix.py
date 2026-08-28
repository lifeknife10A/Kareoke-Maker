#!/usr/bin/env python3

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sound_file
from scipy.ndimage import gaussian_filter1d, maximum_filter1d


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Mix extracted backing vocals into a cleaned instrumental while "
            "suppressing low-confidence lead-vocal leakage."
        )
    )
    parser.add_argument("--instrumental", required=True)
    parser.add_argument("--all-vocals", required=True)
    parser.add_argument("--backing-vocals", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--backing-gain-decibels",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--instrumental-gain-decibels",
        type=float,
        default=-1.0,
    )
    return parser.parse_args()


def calculate_frame_root_mean_square(
    audio: np.ndarray,
    frame_size: int,
) -> np.ndarray:
    frame_count = int(np.ceil(len(audio) / frame_size))
    padded_sample_count = frame_count * frame_size
    padded_audio = np.zeros(
        (padded_sample_count, audio.shape[1]),
        dtype=np.float32,
    )
    padded_audio[: len(audio)] = audio
    audio_frames = padded_audio.reshape(
        frame_count,
        frame_size,
        audio.shape[1],
    )
    return np.sqrt(np.mean(audio_frames ** 2, axis=(1, 2)) + 1e-12)


def sigmoid(values: np.ndarray) -> np.ndarray:
    clipped_values = np.clip(values, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-clipped_values))


def create_backing_vocal_confidence(
    all_vocals: np.ndarray,
    backing_vocals: np.ndarray,
    sample_rate: int,
) -> np.ndarray:
    frame_seconds = 0.10
    frame_size = int(sample_rate * frame_seconds)

    all_vocal_levels = calculate_frame_root_mean_square(
        all_vocals,
        frame_size,
    )
    backing_vocal_levels = calculate_frame_root_mean_square(
        backing_vocals,
        frame_size,
    )

    backing_level_decibels = 20.0 * np.log10(backing_vocal_levels)
    backing_ratio_decibels = 20.0 * np.log10(
        backing_vocal_levels / all_vocal_levels
    )

    ratio_confidence = sigmoid(
        (backing_ratio_decibels + 16.0) / 1.8
    )
    level_confidence = sigmoid(
        (backing_level_decibels + 44.0) / 2.0
    )
    frame_confidence = ratio_confidence * level_confidence

    # Extend confident regions slightly so consonants and reverberation tails
    # are not cut, then use a rounded fade instead of a hard gate.
    frame_confidence = maximum_filter1d(
        frame_confidence,
        size=7,
        mode="nearest",
    )
    frame_confidence = gaussian_filter1d(
        frame_confidence,
        sigma=4.0,
        mode="nearest",
    )
    frame_confidence = np.clip(frame_confidence, 0.0, 1.0)

    frame_positions = np.arange(len(frame_confidence)) * frame_size
    sample_positions = np.arange(len(backing_vocals))
    return np.interp(
        sample_positions,
        frame_positions,
        frame_confidence,
        left=frame_confidence[0],
        right=frame_confidence[-1],
    ).astype(np.float32)


def read_aligned_audio(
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
    arguments = parse_arguments()
    instrumental_path = Path(arguments.instrumental).expanduser().resolve()
    all_vocals_path = Path(arguments.all_vocals).expanduser().resolve()
    backing_vocals_path = Path(arguments.backing_vocals).expanduser().resolve()
    output_path = Path(arguments.output).expanduser().resolve()

    for audio_path in (
        instrumental_path,
        all_vocals_path,
        backing_vocals_path,
    ):
        if not audio_path.exists():
            raise FileNotFoundError(audio_path)
    if output_path.exists():
        raise FileExistsError(output_path)

    instrumental_audio, sample_rate = read_aligned_audio(
        instrumental_path
    )
    all_vocals_audio, _ = read_aligned_audio(
        all_vocals_path,
        sample_rate,
    )
    backing_vocals_audio, _ = read_aligned_audio(
        backing_vocals_path,
        sample_rate,
    )

    sample_count = min(
        len(instrumental_audio),
        len(all_vocals_audio),
        len(backing_vocals_audio),
    )
    instrumental_audio = instrumental_audio[:sample_count]
    all_vocals_audio = all_vocals_audio[:sample_count]
    backing_vocals_audio = backing_vocals_audio[:sample_count]

    backing_confidence = create_backing_vocal_confidence(
        all_vocals_audio,
        backing_vocals_audio,
        sample_rate,
    )
    backing_gain = 10.0 ** (
        arguments.backing_gain_decibels / 20.0
    )
    instrumental_gain = 10.0 ** (
        arguments.instrumental_gain_decibels / 20.0
    )

    retained_backing_vocals = (
        backing_vocals_audio
        * backing_confidence[:, np.newaxis]
        * backing_gain
    )
    mixed_audio = (
        instrumental_audio * instrumental_gain
        + retained_backing_vocals
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="chorus-retained-mix-"
    ) as temporary_directory:
        temporary_wave_path = (
            Path(temporary_directory) / "chorus-retained-mix.wav"
        )
        sound_file.write(
            temporary_wave_path,
            mixed_audio,
            sample_rate,
            subtype="FLOAT",
        )
        run_ffmpeg(temporary_wave_path, output_path)

    active_fraction = float(np.mean(backing_confidence >= 0.5))
    retained_level = float(
        20.0
        * np.log10(
            np.sqrt(np.mean(retained_backing_vocals ** 2) + 1e-12)
        )
    )
    print("CHORUS_RETAINED_MIX_COMPLETE")
    print(f"sample_rate={sample_rate}")
    print(f"duration_seconds={sample_count / sample_rate:.3f}")
    print(f"active_backing_fraction={active_fraction:.3f}")
    print(f"retained_backing_level_decibels={retained_level:.2f}")
    print(f"output={output_path}")


if __name__ == "__main__":
    main()
