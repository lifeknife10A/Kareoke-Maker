from pathlib import Path

import numpy as np
import soundfile as sound_file


workspace_path = Path("/Users/krish/Github/audio-source-separation-learning")
restoration_output_path = (
    workspace_path / "outputs" / "Dum Dum - restoration-experiment"
)
restored_instrumental_path = (
    restoration_output_path
    / "raw"
    / "roformer_vocal_aware_multiband_limited.wav"
)
deux_instrumental_path = (
    restoration_output_path
    / "raw"
    / "roformer-deux"
    / "Dum Dum_Instrumental.wav"
)
hybrid_output_path = (
    restoration_output_path / "raw" / "roformer_hybrid_clean_ending.wav"
)


def calculate_root_mean_square(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(audio ** 2) + 1e-12))


restored_audio, restored_sample_rate = sound_file.read(
    restored_instrumental_path,
    dtype="float32",
    always_2d=True,
)
deux_audio, deux_sample_rate = sound_file.read(
    deux_instrumental_path,
    dtype="float32",
    always_2d=True,
)

if restored_sample_rate != deux_sample_rate:
    raise ValueError("The two instrumentals have different sample rates.")
if restored_audio.shape != deux_audio.shape:
    raise ValueError("The two instrumentals have different shapes.")

# Measure the level near the hand-off so the replacement does not sound quieter.
level_measurement_start_seconds = 160.0
level_measurement_end_seconds = 175.0
measurement_start_sample = int(
    level_measurement_start_seconds * restored_sample_rate
)
measurement_end_sample = int(
    level_measurement_end_seconds * restored_sample_rate
)

restored_root_mean_square = calculate_root_mean_square(
    restored_audio[measurement_start_sample:measurement_end_sample]
)
deux_root_mean_square = calculate_root_mean_square(
    deux_audio[measurement_start_sample:measurement_end_sample]
)
deux_gain = restored_root_mean_square / deux_root_mean_square
deux_gain_decibels = 20 * np.log10(deux_gain)

# Guard against an unexpectedly large correction if another song is used later.
maximum_gain_decibels = 2.0
deux_gain_decibels = min(deux_gain_decibels, maximum_gain_decibels)
deux_gain = 10 ** (deux_gain_decibels / 20.0)
level_matched_deux_audio = deux_audio * deux_gain

# Begin before 2:45 and finish after 2:45 to hide the model change.
crossfade_start_seconds = 163.5
crossfade_end_seconds = 166.5
crossfade_start_sample = int(crossfade_start_seconds * restored_sample_rate)
crossfade_end_sample = int(crossfade_end_seconds * restored_sample_rate)

deux_mix_amount = np.zeros(len(restored_audio), dtype=np.float32)
deux_mix_amount[crossfade_end_sample:] = 1.0
crossfade_sample_count = crossfade_end_sample - crossfade_start_sample

# The raised-cosine curve has zero slope at both ends, avoiding a gain kink.
crossfade_positions = np.linspace(
    0.0,
    np.pi,
    crossfade_sample_count,
    endpoint=False,
)
deux_mix_amount[crossfade_start_sample:crossfade_end_sample] = (
    0.5 - 0.5 * np.cos(crossfade_positions)
)

hybrid_audio = (
    restored_audio * (1.0 - deux_mix_amount[:, np.newaxis])
    + level_matched_deux_audio * deux_mix_amount[:, np.newaxis]
)

sound_file.write(
    hybrid_output_path,
    hybrid_audio,
    restored_sample_rate,
    subtype="FLOAT",
)

print("HYBRID_RESULT")
print(f"deux_gain_decibels={deux_gain_decibels:.3f}")
print(f"crossfade_start_seconds={crossfade_start_seconds:.1f}")
print(f"crossfade_end_seconds={crossfade_end_seconds:.1f}")
print(f"peak_amplitude={np.max(np.abs(hybrid_audio)):.6f}")
print(f"output={hybrid_output_path}")
