from pathlib import Path

import numpy as np
import soundfile as sound_file
from scipy.signal import istft, stft


workspace_path = Path("/Users/krish/Github/audio-source-separation-learning")
roformer_output_path = (
    workspace_path
    / "outputs"
    / "Dum Dum - comparison"
    / "raw"
    / "roformer"
)
instrumental_input_path = roformer_output_path / "Dum Dum_instrumental.wav"
vocal_input_path = roformer_output_path / "Dum Dum_vocals.wav"
restoration_output_path = (
    workspace_path / "outputs" / "Dum Dum - restoration-experiment" / "raw"
)
restoration_output_path.mkdir(parents=True, exist_ok=True)


def calculate_vocal_activity(
    vocal_audio: np.ndarray,
    sample_rate: int,
) -> np.ndarray:
    frame_length = int(sample_rate * 0.1)
    frame_count = int(np.ceil(len(vocal_audio) / frame_length))
    vocal_root_mean_square_values = []

    for frame_index in range(frame_count):
        frame_start = frame_index * frame_length
        frame_end = min(frame_start + frame_length, len(vocal_audio))
        vocal_frame = vocal_audio[frame_start:frame_end]
        frame_root_mean_square = np.sqrt(np.mean(vocal_frame ** 2) + 1e-12)
        vocal_root_mean_square_values.append(frame_root_mean_square)

    vocal_decibel_values = 20 * np.log10(vocal_root_mean_square_values)
    vocal_activity_values = np.clip(
        (vocal_decibel_values - (-38.0)) / (-18.0 - (-38.0)),
        0.0,
        1.0,
    )

    smoothing_frame_count = 21
    smoothing_window = np.hanning(smoothing_frame_count)
    smoothing_window = smoothing_window / np.sum(smoothing_window)
    padding_frame_count = smoothing_frame_count // 2
    padded_activity_values = np.pad(
        vocal_activity_values,
        padding_frame_count,
        mode="edge",
    )
    smoothed_activity_values = np.convolve(
        padded_activity_values,
        smoothing_window,
        mode="valid",
    )

    frame_center_samples = (
        np.arange(frame_count) * frame_length + frame_length / 2
    )
    audio_sample_positions = np.arange(len(vocal_audio))
    return np.interp(
        audio_sample_positions,
        frame_center_samples,
        smoothed_activity_values,
        left=smoothed_activity_values[0],
        right=smoothed_activity_values[-1],
    )


def protect_headroom(audio: np.ndarray) -> tuple[np.ndarray, float]:
    target_peak = 10 ** (-1.0 / 20.0)
    current_peak = np.max(np.abs(audio))
    if current_peak <= target_peak:
        return audio, 0.0

    scale_factor = target_peak / current_peak
    scale_decibels = 20 * np.log10(scale_factor)
    return audio * scale_factor, scale_decibels


def apply_broadband_restoration(
    instrumental_audio: np.ndarray,
    vocal_activity: np.ndarray,
) -> np.ndarray:
    maximum_boost_decibels = 2.5
    boost_decibel_values = maximum_boost_decibels * vocal_activity
    gain_values = 10 ** (boost_decibel_values / 20.0)
    return instrumental_audio * gain_values[:, np.newaxis]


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

        activity_sample_positions = np.clip(
            (time_values * sample_rate).astype(int),
            0,
            len(vocal_activity) - 1,
        )
        activity_for_transforms = vocal_activity[activity_sample_positions]

        maximum_boost_by_frequency = np.interp(
            frequency_values,
            [0, 250, 500, 3500, 5000, sample_rate / 2],
            [0.8, 0.8, 2.0, 2.0, 2.5, 2.5],
        )
        boost_decibel_values = (
            maximum_boost_by_frequency[:, np.newaxis]
            * activity_for_transforms[np.newaxis, :]
        )
        gain_values = 10 ** (boost_decibel_values / 20.0)
        restored_spectrum_values = spectrum_values * gain_values

        _, restored_channel = istft(
            restored_spectrum_values,
            sample_rate,
            window="hann",
            nperseg=transform_length,
            noverlap=transform_overlap,
            input_onesided=True,
            boundary=True,
        )
        restored_channels.append(restored_channel[: len(instrumental_audio)])

    return np.stack(restored_channels, axis=1)


instrumental_audio, instrumental_sample_rate = sound_file.read(
    instrumental_input_path,
    dtype="float32",
    always_2d=True,
)
vocal_audio, vocal_sample_rate = sound_file.read(
    vocal_input_path,
    dtype="float32",
    always_2d=True,
)

if instrumental_sample_rate != vocal_sample_rate:
    raise ValueError("The instrumental and vocal sample rates do not match.")
if instrumental_audio.shape != vocal_audio.shape:
    raise ValueError("The instrumental and vocal audio shapes do not match.")

vocal_activity = calculate_vocal_activity(vocal_audio, instrumental_sample_rate)
broadband_restored_audio = apply_broadband_restoration(
    instrumental_audio,
    vocal_activity,
)
multiband_restored_audio = apply_multiband_restoration(
    instrumental_audio,
    vocal_activity,
    instrumental_sample_rate,
)

broadband_pre_limiter_output_path = (
    restoration_output_path / "roformer_vocal_aware_gain_pre_limiter.wav"
)
multiband_pre_limiter_output_path = (
    restoration_output_path / "roformer_vocal_aware_multiband_pre_limiter.wav"
)
sound_file.write(
    broadband_pre_limiter_output_path,
    broadband_restored_audio,
    instrumental_sample_rate,
    subtype="FLOAT",
)
sound_file.write(
    multiband_pre_limiter_output_path,
    multiband_restored_audio,
    instrumental_sample_rate,
    subtype="FLOAT",
)

broadband_restored_audio, broadband_headroom_change = protect_headroom(
    broadband_restored_audio
)
multiband_restored_audio, multiband_headroom_change = protect_headroom(
    multiband_restored_audio
)

broadband_output_path = restoration_output_path / "roformer_vocal_aware_gain.wav"
multiband_output_path = (
    restoration_output_path / "roformer_vocal_aware_multiband.wav"
)

sound_file.write(
    broadband_output_path,
    broadband_restored_audio,
    instrumental_sample_rate,
    subtype="FLOAT",
)
sound_file.write(
    multiband_output_path,
    multiband_restored_audio,
    instrumental_sample_rate,
    subtype="FLOAT",
)

print("RESTORATION_RESULT")
print(f"maximum_vocal_activity={np.max(vocal_activity):.6f}")
print(f"average_vocal_activity={np.mean(vocal_activity):.6f}")
print(f"broadband_headroom_change_decibels={broadband_headroom_change:.3f}")
print(f"multiband_headroom_change_decibels={multiband_headroom_change:.3f}")
print(f"broadband_pre_limiter_output={broadband_pre_limiter_output_path}")
print(f"multiband_pre_limiter_output={multiband_pre_limiter_output_path}")
print(f"broadband_output={broadband_output_path}")
print(f"multiband_output={multiband_output_path}")
