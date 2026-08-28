from pathlib import Path

import librosa
import numpy as np
import soundfile as sound_file
from scipy.signal import istft, stft


workspace_path = Path("/Users/krish/Github/audio-source-separation-learning")
experiment_path = workspace_path / "outputs" / "Dum Dum - restoration-experiment"
hybrid_input_path = (
    experiment_path / "raw" / "roformer_hybrid_clean_ending.wav"
)
vocal_input_path = (
    experiment_path
    / "raw"
    / "roformer-deux"
    / "Dum Dum_Vocals.wav"
)
gentle_output_path = (
    experiment_path / "raw" / "roformer_hybrid_final_vocal_gentle.wav"
)
strong_output_path = (
    experiment_path / "raw" / "roformer_hybrid_final_vocal_strong.wav"
)
correlation_output_path = (
    experiment_path / "raw" / "roformer_hybrid_final_vocal_correlation.wav"
)
combined_output_path = (
    experiment_path / "raw" / "roformer_hybrid_final_vocal_combined.wav"
)
combined_lifted_output_path = (
    experiment_path
    / "raw"
    / "roformer_hybrid_final_vocal_combined_lifted.wav"
)


def fill_missing_fundamental_frequencies(
    fundamental_frequencies: np.ndarray,
) -> np.ndarray:
    valid_positions = np.flatnonzero(np.isfinite(fundamental_frequencies))
    if len(valid_positions) == 0:
        raise ValueError("No sung pitch was detected in the final section.")

    all_positions = np.arange(len(fundamental_frequencies))
    return np.interp(
        all_positions,
        valid_positions,
        fundamental_frequencies[valid_positions],
    )


def build_harmonic_mask(
    frequency_values: np.ndarray,
    time_values: np.ndarray,
    fundamental_frequency_values: np.ndarray,
    maximum_attenuation_decibels: float,
) -> np.ndarray:
    harmonic_mask = np.zeros(
        (len(frequency_values), len(time_values)),
        dtype=np.float32,
    )

    for time_index, fundamental_frequency in enumerate(
        fundamental_frequency_values
    ):
        for harmonic_number in range(1, 19):
            harmonic_frequency = fundamental_frequency * harmonic_number
            if harmonic_frequency > 5000.0:
                break

            # Keep each cut narrow. The width grows slightly for higher harmonics.
            standard_deviation_hertz = max(8.0, harmonic_frequency * 0.010)
            frequency_distance = frequency_values - harmonic_frequency
            harmonic_curve = np.exp(
                -0.5 * (frequency_distance / standard_deviation_hertz) ** 2
            )
            harmonic_mask[:, time_index] = np.maximum(
                harmonic_mask[:, time_index],
                harmonic_curve,
            )

    # Begin gently before 2:55 so there is no sudden timbre change.
    processing_start_seconds = 174.5
    full_processing_seconds = 175.3
    processing_amount = np.clip(
        (time_values - processing_start_seconds)
        / (full_processing_seconds - processing_start_seconds),
        0.0,
        1.0,
    )
    processing_amount = 0.5 - 0.5 * np.cos(np.pi * processing_amount)

    attenuation_decibels = (
        maximum_attenuation_decibels
        * harmonic_mask
        * processing_amount[np.newaxis, :]
    )
    return 10 ** (-attenuation_decibels / 20.0)


def clean_vocal_harmonics(
    hybrid_audio: np.ndarray,
    vocal_audio: np.ndarray,
    sample_rate: int,
    maximum_attenuation_decibels: float,
) -> np.ndarray:
    middle_audio = (hybrid_audio[:, 0] + hybrid_audio[:, 1]) / 2.0
    side_audio = (hybrid_audio[:, 0] - hybrid_audio[:, 1]) / 2.0
    vocal_middle_audio = (vocal_audio[:, 0] + vocal_audio[:, 1]) / 2.0

    transform_length = 8192
    transform_overlap = 7168
    transform_hop_length = transform_length - transform_overlap

    frequency_values, time_values, middle_spectrum = stft(
        middle_audio,
        sample_rate,
        window="hann",
        nperseg=transform_length,
        noverlap=transform_overlap,
        boundary="zeros",
        padded=True,
    )

    analysis_start_seconds = 173.5
    analysis_start_sample = int(analysis_start_seconds * sample_rate)
    vocal_analysis_audio = vocal_middle_audio[analysis_start_sample:]
    detected_fundamental_frequencies, _, _ = librosa.pyin(
        vocal_analysis_audio,
        fmin=150.0,
        fmax=330.0,
        sr=sample_rate,
        frame_length=transform_length,
        hop_length=transform_hop_length,
    )
    detected_fundamental_frequencies = (
        fill_missing_fundamental_frequencies(
            detected_fundamental_frequencies
        )
    )
    pitch_time_values = (
        librosa.times_like(
            detected_fundamental_frequencies,
            sr=sample_rate,
            hop_length=transform_hop_length,
        )
        + analysis_start_seconds
    )
    fundamental_frequency_values = np.interp(
        time_values,
        pitch_time_values,
        detected_fundamental_frequencies,
        left=detected_fundamental_frequencies[0],
        right=detected_fundamental_frequencies[-1],
    )

    harmonic_gain_values = build_harmonic_mask(
        frequency_values,
        time_values,
        fundamental_frequency_values,
        maximum_attenuation_decibels,
    )
    cleaned_middle_spectrum = middle_spectrum * harmonic_gain_values

    _, cleaned_middle_audio = istft(
        cleaned_middle_spectrum,
        sample_rate,
        window="hann",
        nperseg=transform_length,
        noverlap=transform_overlap,
        input_onesided=True,
        boundary=True,
    )
    cleaned_middle_audio = cleaned_middle_audio[: len(hybrid_audio)]

    cleaned_audio = np.column_stack(
        (
            cleaned_middle_audio + side_audio,
            cleaned_middle_audio - side_audio,
        )
    )
    return cleaned_audio


def cancel_correlated_vocal(
    instrumental_audio: np.ndarray,
    vocal_audio: np.ndarray,
    sample_rate: int,
) -> tuple[np.ndarray, float]:
    instrumental_middle_audio = (
        instrumental_audio[:, 0] + instrumental_audio[:, 1]
    ) / 2.0
    instrumental_side_audio = (
        instrumental_audio[:, 0] - instrumental_audio[:, 1]
    ) / 2.0
    vocal_middle_audio = (vocal_audio[:, 0] + vocal_audio[:, 1]) / 2.0

    measurement_start_sample = int(175.0 * sample_rate)
    measurement_end_sample = int(179.0 * sample_rate)
    measured_instrumental = instrumental_middle_audio[
        measurement_start_sample:measurement_end_sample
    ]
    measured_vocal = vocal_middle_audio[
        measurement_start_sample:measurement_end_sample
    ]

    cancellation_amount = float(
        np.dot(measured_instrumental, measured_vocal)
        / (np.dot(measured_vocal, measured_vocal) + 1e-12)
    )
    cancellation_amount = float(np.clip(cancellation_amount, 0.0, 0.08))

    audio_time_values = np.arange(len(instrumental_audio)) / sample_rate
    cancellation_envelope = np.clip(
        (audio_time_values - 174.5) / (175.3 - 174.5),
        0.0,
        1.0,
    )
    cancellation_envelope = (
        0.5 - 0.5 * np.cos(np.pi * cancellation_envelope)
    )

    cleaned_middle_audio = (
        instrumental_middle_audio
        - cancellation_amount
        * vocal_middle_audio
        * cancellation_envelope
    )
    cleaned_audio = np.column_stack(
        (
            cleaned_middle_audio + instrumental_side_audio,
            cleaned_middle_audio - instrumental_side_audio,
        )
    )
    return cleaned_audio, cancellation_amount


def lift_final_accompaniment(
    audio: np.ndarray,
    sample_rate: int,
) -> np.ndarray:
    audio_time_values = np.arange(len(audio)) / sample_rate
    lift_envelope = np.clip(
        (audio_time_values - 174.5) / (175.3 - 174.5),
        0.0,
        1.0,
    )
    lift_envelope = 0.5 - 0.5 * np.cos(np.pi * lift_envelope)
    maximum_lift_decibels = 1.5
    gain_values = 10 ** (
        (maximum_lift_decibels * lift_envelope) / 20.0
    )
    return audio * gain_values[:, np.newaxis]


hybrid_audio, hybrid_sample_rate = sound_file.read(
    hybrid_input_path,
    dtype="float32",
    always_2d=True,
)
vocal_audio, vocal_sample_rate = sound_file.read(
    vocal_input_path,
    dtype="float32",
    always_2d=True,
)

if hybrid_sample_rate != vocal_sample_rate:
    raise ValueError("The hybrid and vocal sample rates do not match.")
if hybrid_audio.shape != vocal_audio.shape:
    raise ValueError("The hybrid and vocal audio shapes do not match.")

gentle_audio = clean_vocal_harmonics(
    hybrid_audio,
    vocal_audio,
    hybrid_sample_rate,
    maximum_attenuation_decibels=3.5,
)
strong_audio = clean_vocal_harmonics(
    hybrid_audio,
    vocal_audio,
    hybrid_sample_rate,
    maximum_attenuation_decibels=6.0,
)
correlation_audio, correlation_cancellation_amount = cancel_correlated_vocal(
    hybrid_audio,
    vocal_audio,
    hybrid_sample_rate,
)
combined_audio, combined_cancellation_amount = cancel_correlated_vocal(
    gentle_audio,
    vocal_audio,
    hybrid_sample_rate,
)
combined_lifted_audio = lift_final_accompaniment(
    combined_audio,
    hybrid_sample_rate,
)

sound_file.write(
    gentle_output_path,
    gentle_audio,
    hybrid_sample_rate,
    subtype="FLOAT",
)
sound_file.write(
    strong_output_path,
    strong_audio,
    hybrid_sample_rate,
    subtype="FLOAT",
)
sound_file.write(
    correlation_output_path,
    correlation_audio,
    hybrid_sample_rate,
    subtype="FLOAT",
)
sound_file.write(
    combined_output_path,
    combined_audio,
    hybrid_sample_rate,
    subtype="FLOAT",
)
sound_file.write(
    combined_lifted_output_path,
    combined_lifted_audio,
    hybrid_sample_rate,
    subtype="FLOAT",
)

print("FINAL_VOCAL_CLEANING_RESULT")
print("detected_target_pitch=approximately_A3_220_hertz")
print("processing_region=174.5_seconds_to_end")
print("gentle_attenuation_decibels=3.5")
print("strong_attenuation_decibels=6.0")
print(f"gentle_peak_amplitude={np.max(np.abs(gentle_audio)):.6f}")
print(f"strong_peak_amplitude={np.max(np.abs(strong_audio)):.6f}")
print(
    "correlation_cancellation_amount="
    f"{correlation_cancellation_amount:.6f}"
)
print(
    "combined_cancellation_amount="
    f"{combined_cancellation_amount:.6f}"
)
print(f"gentle_output={gentle_output_path}")
print(f"strong_output={strong_output_path}")
print(f"correlation_output={correlation_output_path}")
print(f"combined_output={combined_output_path}")
print(f"combined_lifted_output={combined_lifted_output_path}")
