import argparse
import json
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile as sound_file
from scipy.signal import istft, stft
from song_source import create_safe_file_name, download_youtube_audio
from tqdm import tqdm

workspace_path = Path(__file__).resolve().parents[1]


def find_environment_executable(
    environment_path: Path,
    executable_name: str,
    operating_system_name: str | None = None,
) -> Path:
    selected_operating_system = operating_system_name or os.name
    if selected_operating_system == "nt":
        return environment_path / "Scripts" / f"{executable_name}.exe"
    return environment_path / "bin" / executable_name


separator_path = find_environment_executable(
    workspace_path / ".venv",
    "melband-roformer-infer",
)
model_cache_path = workspace_path / ".model-cache" / "melband-roformer"
primary_model_name = "melband-roformer-kim-vocals"
secondary_model_name = (
    "roformer-model-melband-roformer-deux-by-becruily"
)


def choose_separator_backend(
    operating_system_name: str | None = None,
    machine_name: str | None = None,
) -> tuple[str, str]:
    selected_operating_system = (
        operating_system_name or platform.system()
    ).casefold()
    selected_machine = (machine_name or platform.machine()).casefold()
    if selected_operating_system == "darwin" and selected_machine == "arm64":
        return "mlx", "mps"
    return "torch", "cpu"


def parse_arguments() -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser(
        prog="kareoke",
        description=(
            "Create one stereo instrumental from a local file or YouTube song."
        ),
    )
    argument_parser.add_argument(
        "input_audio",
        help="Local song path or YouTube video URL.",
    )
    argument_parser.add_argument(
        "--mode",
        choices=["clean", "rich"],
        help="Clean separation (default for files) or subtle reconstruction "
             "(default for YouTube).",
    )
    argument_parser.add_argument(
        "--no-guide",
        action="store_true",
        help="Omit the soft melody guide in rich mode.",
    )
    argument_parser.add_argument(
        "--output-directory",
        type=Path,
        help="Defaults to Downloads for links or the source folder for files.",
    )
    argument_parser.add_argument(
        "--vocals-output",
        help=(
            "Optional WAV path for saving the separated vocal stem. "
            "This is used by the karaoke-video workflow."
        ),
    )
    return argument_parser.parse_args()


def run_command(command: list[str], environment: dict | None = None) -> None:
    subprocess.run(
        command,
        check=True,
        env=environment,
    )


def inspect_audio(audio_path: Path) -> dict:
    completed_process = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-show_entries",
            "stream=codec_type,sample_rate,channels",
            "-of",
            "json",
            str(audio_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    information = json.loads(completed_process.stdout)
    audio_streams = [
        stream
        for stream in information.get("streams", [])
        if stream.get("codec_type") == "audio"
    ]
    if not audio_streams:
        raise ValueError("The input file does not contain a readable audio stream.")

    return {
        "duration": float(information["format"]["duration"]),
        "sample_rate": int(audio_streams[0]["sample_rate"]),
        "channels": int(audio_streams[0]["channels"]),
    }


def choose_output_path(directory: Path, song_title: str) -> Path:
    output_file_name = f"{song_title} – Instrumental.mp3"
    output_path = directory / output_file_name
    if not output_path.exists():
        return output_path

    copy_number = 2
    while True:
        output_file_name = (
            f"{song_title} – Instrumental ({copy_number}).mp3"
        )
        output_path = directory / output_file_name
        if not output_path.exists():
            return output_path
        copy_number += 1


def prepare_input(input_audio_path: Path, prepared_input_path: Path) -> None:
    run_command(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(input_audio_path),
            "-vn",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-c:a",
            "pcm_f32le",
            str(prepared_input_path),
        ]
    )


def run_separator(
    model_name: str,
    input_folder_path: Path,
    output_folder_path: Path,
) -> None:
    command_environment = os.environ.copy()
    separator_backend, separator_device = choose_separator_backend()
    command_environment["MELBAND_ROFORMER_MODELS_PATH"] = str(
        model_cache_path
    )
    if separator_device == "cpu":
        processor_count = os.cpu_count() or 4
        safe_thread_count = max(1, min(8, processor_count))
        command_environment.setdefault(
            "OMP_NUM_THREADS",
            str(safe_thread_count),
        )
        command_environment.setdefault(
            "MKL_NUM_THREADS",
            str(safe_thread_count),
        )
    run_command(
        [
            str(separator_path),
            "--model",
            model_name,
            "--models_dir",
            str(model_cache_path),
            "--input_folder",
            str(input_folder_path),
            "--store_dir",
            str(output_folder_path),
            "--backend",
            separator_backend,
            "--device",
            separator_device,
        ],
        environment=command_environment,
    )


def find_stem_file(output_folder_path: Path, stem_name: str) -> Path:
    matching_paths = [
        path
        for path in output_folder_path.rglob("*.wav")
        if stem_name.lower() in path.name.lower()
    ]
    if len(matching_paths) != 1:
        raise FileNotFoundError(
            f"Expected one {stem_name} stem, found {len(matching_paths)}."
        )
    return matching_paths[0]


def calculate_frame_levels(
    audio: np.ndarray,
    sample_rate: int,
    frame_seconds: float,
) -> tuple[np.ndarray, np.ndarray]:
    frame_length = max(1, int(sample_rate * frame_seconds))
    frame_count = int(np.ceil(len(audio) / frame_length))
    frame_levels = np.zeros(frame_count, dtype=np.float32)
    frame_positions = np.zeros(frame_count, dtype=np.float64)

    for frame_index in range(frame_count):
        frame_start = frame_index * frame_length
        frame_end = min(frame_start + frame_length, len(audio))
        audio_frame = audio[frame_start:frame_end]
        frame_levels[frame_index] = np.sqrt(
            np.mean(audio_frame ** 2) + 1e-12
        )
        frame_positions[frame_index] = (frame_start + frame_end) / 2.0

    return frame_levels, frame_positions


def smooth_frame_values(
    frame_values: np.ndarray,
    smoothing_frame_count: int,
) -> np.ndarray:
    if len(frame_values) < 2:
        return frame_values
    smoothing_frame_count = min(smoothing_frame_count, len(frame_values))
    if smoothing_frame_count % 2 == 0:
        smoothing_frame_count -= 1
    if smoothing_frame_count < 3:
        return frame_values

    smoothing_window = np.hanning(smoothing_frame_count)
    smoothing_window = smoothing_window / np.sum(smoothing_window)
    padding_count = smoothing_frame_count // 2
    padded_values = np.pad(frame_values, padding_count, mode="edge")
    return np.convolve(padded_values, smoothing_window, mode="valid")


def calculate_vocal_activity(
    vocal_audio: np.ndarray,
    sample_rate: int,
) -> np.ndarray:
    vocal_mono_audio = np.mean(vocal_audio, axis=1)
    frame_levels, frame_positions = calculate_frame_levels(
        vocal_mono_audio,
        sample_rate,
        frame_seconds=0.1,
    )
    frame_decibel_values = 20 * np.log10(frame_levels + 1e-12)
    vocal_activity_frames = np.clip(
        (frame_decibel_values - (-38.0)) / (-18.0 - (-38.0)),
        0.0,
        1.0,
    )
    vocal_activity_frames = smooth_frame_values(
        vocal_activity_frames,
        smoothing_frame_count=21,
    )
    audio_positions = np.arange(len(vocal_audio))
    return np.interp(
        audio_positions,
        frame_positions,
        vocal_activity_frames,
        left=vocal_activity_frames[0],
        right=vocal_activity_frames[-1],
    )


def apply_multiband_restoration(
    instrumental_audio: np.ndarray,
    vocal_activity: np.ndarray,
    sample_rate: int,
) -> np.ndarray:
    restored_channels = []
    transform_length = 4096
    transform_overlap = 3072

    for channel_index in range(instrumental_audio.shape[1]):
        frequency_values, time_values, spectrum_values = stft(
            instrumental_audio[:, channel_index],
            sample_rate,
            window="hann",
            nperseg=transform_length,
            noverlap=transform_overlap,
            boundary="zeros",
            padded=True,
        )
        activity_positions = np.clip(
            (time_values * sample_rate).astype(int),
            0,
            len(vocal_activity) - 1,
        )
        transform_activity = vocal_activity[activity_positions]
        maximum_boost_decibels = np.interp(
            frequency_values,
            [0, 250, 500, 3500, 5000, sample_rate / 2],
            [0.8, 0.8, 2.0, 2.0, 2.5, 2.5],
        )
        boost_decibels = (
            maximum_boost_decibels[:, np.newaxis]
            * transform_activity[np.newaxis, :]
        )
        restored_spectrum = spectrum_values * (
            10 ** (boost_decibels / 20.0)
        )
        _, restored_channel = istft(
            restored_spectrum,
            sample_rate,
            window="hann",
            nperseg=transform_length,
            noverlap=transform_overlap,
            input_onesided=True,
            boundary=True,
        )
        restored_channels.append(restored_channel[: len(instrumental_audio)])

    return np.stack(restored_channels, axis=1)


def blend_secondary_model(
    restored_primary_audio: np.ndarray,
    secondary_instrumental_audio: np.ndarray,
    vocal_activity: np.ndarray,
) -> np.ndarray:
    restored_root_mean_square = np.sqrt(
        np.mean(restored_primary_audio ** 2) + 1e-12
    )
    secondary_root_mean_square = np.sqrt(
        np.mean(secondary_instrumental_audio ** 2) + 1e-12
    )
    secondary_gain_decibels = 20 * np.log10(
        restored_root_mean_square / secondary_root_mean_square
    )
    secondary_gain_decibels = float(
        np.clip(secondary_gain_decibels, -2.0, 2.0)
    )
    level_matched_secondary_audio = secondary_instrumental_audio * (
        10 ** (secondary_gain_decibels / 20.0)
    )

    # A small ensemble contribution helps independent model errors average out.
    # The restored primary remains dominant and quiet openings remain untouched.
    maximum_secondary_mix = 0.15
    secondary_mix_amount = maximum_secondary_mix * vocal_activity
    return (
        restored_primary_audio
        * (1.0 - secondary_mix_amount[:, np.newaxis])
        + level_matched_secondary_audio
        * secondary_mix_amount[:, np.newaxis]
    )


def calculate_exposed_vocal_amount(
    instrumental_audio: np.ndarray,
    vocal_audio: np.ndarray,
    sample_rate: int,
) -> np.ndarray:
    instrumental_mono_audio = np.mean(instrumental_audio, axis=1)
    vocal_mono_audio = np.mean(vocal_audio, axis=1)
    instrumental_levels, frame_positions = calculate_frame_levels(
        instrumental_mono_audio,
        sample_rate,
        frame_seconds=0.5,
    )
    vocal_levels, _ = calculate_frame_levels(
        vocal_mono_audio,
        sample_rate,
        frame_seconds=0.5,
    )
    instrumental_decibels = 20 * np.log10(instrumental_levels + 1e-12)
    vocal_decibels = 20 * np.log10(vocal_levels + 1e-12)
    vocal_over_instrumental = vocal_decibels - instrumental_decibels

    exposure_frames = np.clip(
        (vocal_over_instrumental - 3.0) / 9.0,
        0.0,
        1.0,
    )
    audible_vocal_frames = np.clip(
        (vocal_decibels - (-42.0)) / 18.0,
        0.0,
        1.0,
    )
    exposure_frames = exposure_frames * audible_vocal_frames
    exposure_frames = smooth_frame_values(
        exposure_frames,
        smoothing_frame_count=5,
    )

    audio_positions = np.arange(len(instrumental_audio))
    return np.interp(
        audio_positions,
        frame_positions,
        exposure_frames,
        left=exposure_frames[0],
        right=exposure_frames[-1],
    )


def cancel_correlated_vocal(
    instrumental_audio: np.ndarray,
    vocal_audio: np.ndarray,
    exposure_amount: np.ndarray,
    sample_rate: int,
) -> np.ndarray:
    instrumental_middle_audio = np.mean(instrumental_audio, axis=1)
    instrumental_side_audio = (
        instrumental_audio[:, 0] - instrumental_audio[:, 1]
    ) / 2.0
    vocal_middle_audio = np.mean(vocal_audio, axis=1)

    frame_length = int(sample_rate * 1.0)
    frame_count = int(np.ceil(len(instrumental_audio) / frame_length))
    cancellation_frames = np.zeros(frame_count, dtype=np.float32)
    frame_positions = np.zeros(frame_count, dtype=np.float64)

    for frame_index in range(frame_count):
        frame_start = frame_index * frame_length
        frame_end = min(frame_start + frame_length, len(instrumental_audio))
        instrumental_frame = instrumental_middle_audio[frame_start:frame_end]
        vocal_frame = vocal_middle_audio[frame_start:frame_end]
        cancellation_amount = np.dot(instrumental_frame, vocal_frame) / (
            np.dot(vocal_frame, vocal_frame) + 1e-12
        )
        cancellation_frames[frame_index] = np.clip(
            cancellation_amount,
            0.0,
            0.08,
        )
        frame_positions[frame_index] = (frame_start + frame_end) / 2.0

    cancellation_frames = smooth_frame_values(
        cancellation_frames,
        smoothing_frame_count=5,
    )
    audio_positions = np.arange(len(instrumental_audio))
    cancellation_amount = np.interp(
        audio_positions,
        frame_positions,
        cancellation_frames,
        left=cancellation_frames[0],
        right=cancellation_frames[-1],
    )
    cancellation_amount = cancellation_amount * exposure_amount
    cleaned_middle_audio = (
        instrumental_middle_audio
        - vocal_middle_audio * cancellation_amount
    )
    return np.column_stack(
        (
            cleaned_middle_audio + instrumental_side_audio,
            cleaned_middle_audio - instrumental_side_audio,
        )
    )


def attenuate_exposed_vocal_harmonics(
    instrumental_audio: np.ndarray,
    vocal_audio: np.ndarray,
    exposure_amount: np.ndarray,
    sample_rate: int,
) -> np.ndarray:
    if np.max(exposure_amount) < 0.25:
        return instrumental_audio

    instrumental_middle_audio = np.mean(instrumental_audio, axis=1)
    instrumental_side_audio = (
        instrumental_audio[:, 0] - instrumental_audio[:, 1]
    ) / 2.0
    vocal_middle_audio = np.mean(vocal_audio, axis=1)

    pitch_sample_rate = 22050
    vocal_for_pitch = librosa.resample(
        vocal_middle_audio,
        orig_sr=sample_rate,
        target_sr=pitch_sample_rate,
    )
    pitch_frame_length = 4096
    pitch_hop_length = 512
    fundamental_frequencies, _, voiced_probabilities = librosa.pyin(
        vocal_for_pitch,
        fmin=80.0,
        fmax=600.0,
        sr=pitch_sample_rate,
        frame_length=pitch_frame_length,
        hop_length=pitch_hop_length,
    )
    pitch_time_values = librosa.times_like(
        fundamental_frequencies,
        sr=pitch_sample_rate,
        hop_length=pitch_hop_length,
    )
    valid_pitch_positions = np.flatnonzero(
        np.isfinite(fundamental_frequencies)
    )
    if len(valid_pitch_positions) < 3:
        return instrumental_audio
    fundamental_frequencies = np.interp(
        np.arange(len(fundamental_frequencies)),
        valid_pitch_positions,
        fundamental_frequencies[valid_pitch_positions],
    )
    voiced_probabilities = np.nan_to_num(voiced_probabilities, nan=0.0)

    transform_length = 8192
    transform_overlap = 7168
    frequency_values, time_values, middle_spectrum = stft(
        instrumental_middle_audio,
        sample_rate,
        window="hann",
        nperseg=transform_length,
        noverlap=transform_overlap,
        boundary="zeros",
        padded=True,
    )
    pitch_for_transforms = np.interp(
        time_values,
        pitch_time_values,
        fundamental_frequencies,
    )
    voiced_probability_for_transforms = np.interp(
        time_values,
        pitch_time_values,
        voiced_probabilities,
    )
    exposure_positions = np.clip(
        (time_values * sample_rate).astype(int),
        0,
        len(exposure_amount) - 1,
    )
    transform_exposure = exposure_amount[exposure_positions]
    transform_exposure = transform_exposure * np.clip(
        (voiced_probability_for_transforms - 0.55) / 0.35,
        0.0,
        1.0,
    )

    harmonic_mask = np.zeros_like(np.abs(middle_spectrum), dtype=np.float32)
    active_time_indices = np.flatnonzero(transform_exposure > 0.05)
    for time_index in active_time_indices:
        fundamental_frequency = pitch_for_transforms[time_index]
        for harmonic_number in range(1, 19):
            harmonic_frequency = fundamental_frequency * harmonic_number
            if harmonic_frequency > 5000.0:
                break
            standard_deviation_hertz = max(
                8.0,
                harmonic_frequency * 0.010,
            )
            harmonic_curve = np.exp(
                -0.5
                * (
                    (frequency_values - harmonic_frequency)
                    / standard_deviation_hertz
                )
                ** 2
            )
            harmonic_mask[:, time_index] = np.maximum(
                harmonic_mask[:, time_index],
                harmonic_curve,
            )

    maximum_attenuation_decibels = 3.5
    attenuation_decibels = (
        maximum_attenuation_decibels
        * harmonic_mask
        * transform_exposure[np.newaxis, :]
    )
    cleaned_middle_spectrum = middle_spectrum * (
        10 ** (-attenuation_decibels / 20.0)
    )
    _, cleaned_middle_audio = istft(
        cleaned_middle_spectrum,
        sample_rate,
        window="hann",
        nperseg=transform_length,
        noverlap=transform_overlap,
        input_onesided=True,
        boundary=True,
    )
    cleaned_middle_audio = cleaned_middle_audio[: len(instrumental_audio)]
    return np.column_stack(
        (
            cleaned_middle_audio + instrumental_side_audio,
            cleaned_middle_audio - instrumental_side_audio,
        )
    )


def protect_headroom(audio: np.ndarray, peak_decibels: float = -1.0) -> np.ndarray:
    target_peak = 10 ** (peak_decibels / 20.0)
    current_peak = np.max(np.abs(audio))
    if current_peak <= target_peak:
        return audio
    return audio * (target_peak / current_peak)


def load_stereo_audio(audio_path: Path) -> tuple[np.ndarray, int]:
    audio, sample_rate = sound_file.read(
        audio_path,
        dtype="float32",
        always_2d=True,
    )
    if audio.shape[1] != 2:
        raise ValueError(f"Expected stereo audio from {audio_path.name}.")
    return audio, sample_rate


def match_audio_shapes(
    audio_arrays: list[np.ndarray],
) -> list[np.ndarray]:
    shortest_length = min(len(audio) for audio in audio_arrays)
    return [audio[:shortest_length] for audio in audio_arrays]


def main() -> None:
    arguments = parse_arguments()
    is_link = "://" in arguments.input_audio
    mode = arguments.mode or ("rich" if is_link else "clean")
    if arguments.no_guide and mode != "rich":
        raise ValueError("--no-guide requires rich mode.")
    vocal_output_path = None
    if arguments.vocals_output:
        vocal_output_path = Path(arguments.vocals_output).expanduser().resolve()
    if not separator_path.is_file():
        raise FileNotFoundError(f"Separator is missing: {separator_path}")
    if vocal_output_path is not None and vocal_output_path.exists():
        raise FileExistsError(
            f"Vocal output already exists: {vocal_output_path}"
        )

    with tempfile.TemporaryDirectory(prefix="kareoke-") as temporary_folder:
        temporary_folder_path = Path(temporary_folder)
        if is_link:
            input_audio_path, information = download_youtube_audio(
                arguments.input_audio, temporary_folder_path, convert_to_mp3=False
            )
            title = information.get("track") or information.get("title") or "Song"
            # Leave room for the suffix even with multi-byte song titles.
            title = create_safe_file_name(title).encode("utf-8")[:200].decode(
                "utf-8", errors="ignore"
            )
            default_directory = Path.home() / "Downloads"
        else:
            input_audio_path = Path(arguments.input_audio).expanduser().resolve()
            if not input_audio_path.is_file():
                raise FileNotFoundError(f"Input audio not found: {input_audio_path}")
            title = input_audio_path.stem
            default_directory = input_audio_path.parent

        output_directory = arguments.output_directory or default_directory
        output_directory = output_directory.expanduser().resolve()
        output_directory.mkdir(parents=True, exist_ok=True)
        output_audio_path = choose_output_path(output_directory, title)
        input_information = inspect_audio(input_audio_path)
        input_folder_path = temporary_folder_path / "input"
        primary_output_folder_path = temporary_folder_path / "primary"
        secondary_output_folder_path = temporary_folder_path / "secondary"
        input_folder_path.mkdir()
        primary_output_folder_path.mkdir()
        secondary_output_folder_path.mkdir()
        prepared_input_path = input_folder_path / "song.wav"

        with tqdm(
            total=7,
            unit="stage",
            dynamic_ncols=True,
            desc="Preparing audio",
        ) as progress_bar:
            prepare_input(input_audio_path, prepared_input_path)
            progress_bar.update(1)

            progress_bar.set_description("Primary RoFormer")
            run_separator(
                primary_model_name,
                input_folder_path,
                primary_output_folder_path,
            )
            progress_bar.update(1)

            progress_bar.set_description("Secondary RoFormer")
            run_separator(
                secondary_model_name,
                input_folder_path,
                secondary_output_folder_path,
            )
            progress_bar.update(1)

            primary_instrumental_path = find_stem_file(
                primary_output_folder_path,
                "instrumental",
            )
            primary_vocal_path = find_stem_file(
                primary_output_folder_path,
                "vocal",
            )
            secondary_instrumental_path = find_stem_file(
                secondary_output_folder_path,
                "instrumental",
            )

            cleaned_wave_path = temporary_folder_path / "cleaned.wav"
            if mode == "rich":
                from arrangement import reconstruct
                from audio_export import export

                progress_bar.set_description("Comparing V2 arrangements")
                sections = reconstruct(
                    prepared_input_path,
                    primary_instrumental_path,
                    secondary_instrumental_path,
                    primary_vocal_path,
                    cleaned_wave_path,
                    include_guide=not arguments.no_guide,
                )
                progress_bar.update(3)
                if vocal_output_path is not None:
                    vocal_output_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(primary_vocal_path, vocal_output_path)
                progress_bar.set_description("Verifying instrumental")
                peak = export(cleaned_wave_path, output_audio_path)
                tqdm.write(f"Compared {len(sections)} sections. True peak {peak:.1f} dBTP.")
            else:
                primary_instrumental_audio, sample_rate = load_stereo_audio(
                    primary_instrumental_path
                )
                primary_vocal_audio, vocal_sample_rate = load_stereo_audio(
                    primary_vocal_path
                )
                secondary_instrumental_audio, secondary_sample_rate = (
                    load_stereo_audio(secondary_instrumental_path)
                )
                if not (
                    sample_rate == vocal_sample_rate == secondary_sample_rate
                ):
                    raise ValueError("Separated stem sample rates do not match.")
                (
                    primary_instrumental_audio,
                    primary_vocal_audio,
                    secondary_instrumental_audio,
                ) = match_audio_shapes(
                    [
                        primary_instrumental_audio,
                        primary_vocal_audio,
                        secondary_instrumental_audio,
                    ]
                )

                if vocal_output_path is not None:
                    vocal_output_path.parent.mkdir(parents=True, exist_ok=True)
                    sound_file.write(
                        vocal_output_path,
                        primary_vocal_audio,
                        sample_rate,
                        subtype="FLOAT",
                    )

                progress_bar.set_description("Restoring dynamics")
                vocal_activity = calculate_vocal_activity(
                    primary_vocal_audio,
                    sample_rate,
                )
                restored_primary_audio = apply_multiband_restoration(
                    primary_instrumental_audio,
                    vocal_activity,
                    sample_rate,
                )
                progress_bar.update(1)

                progress_bar.set_description("Combining models")
                combined_audio = blend_secondary_model(
                    restored_primary_audio,
                    secondary_instrumental_audio,
                    vocal_activity,
                )
                progress_bar.update(1)

                progress_bar.set_description("Cleaning vocal residue")
                exposure_amount = calculate_exposed_vocal_amount(
                    combined_audio,
                    primary_vocal_audio,
                    sample_rate,
                )
                cleaned_audio = cancel_correlated_vocal(
                    combined_audio,
                    primary_vocal_audio,
                    exposure_amount,
                    sample_rate,
                )
                cleaned_audio = attenuate_exposed_vocal_harmonics(
                    cleaned_audio,
                    primary_vocal_audio,
                    exposure_amount,
                    sample_rate,
                )
                if not np.isfinite(cleaned_audio).all():
                    raise ValueError("The instrumental contains invalid samples.")
                cleaned_audio = protect_headroom(cleaned_audio)
                sound_file.write(
                    cleaned_wave_path,
                    cleaned_audio,
                    sample_rate,
                    subtype="FLOAT",
                )
                progress_bar.update(1)

                progress_bar.set_description("Exporting instrumental")
                run_command(
                    [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-n",
                        "-i",
                        str(cleaned_wave_path),
                        "-af",
                        (
                            "alimiter=limit=0.891251:attack=5:release=100:"
                            "level=false:latency=true"
                        ),
                        "-codec:a",
                        "libmp3lame",
                        "-b:a",
                        "320k",
                        str(output_audio_path),
                    ]
                )
            output_information = inspect_audio(output_audio_path)
            duration_difference = abs(
                output_information["duration"] - input_information["duration"]
            )
            if duration_difference > 0.15:
                raise ValueError(
                    "The output duration does not match the input duration."
                )
            if output_information["channels"] != 2:
                raise ValueError("The output is not stereo.")
            progress_bar.update(1)
            progress_bar.set_description("Complete")

    print()
    print(f"Instrumental saved: {output_audio_path}")
    if vocal_output_path is not None:
        print(f"Vocal timing stem saved: {vocal_output_path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nKareoke cancelled.")
        raise SystemExit(130)
    except Exception as error:
        print(f"\nKareoke failed: {error}")
        raise SystemExit(1)
