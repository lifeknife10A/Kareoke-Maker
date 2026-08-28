from pathlib import Path
import random
from time import perf_counter

import torch
from demucs_infer import DemucsSeparator
from demucs_infer.audio import save_audio


input_audio_path = Path("/Users/krish/Downloads/Dum Dum.mp3")
workspace_path = Path("/Users/krish/Github/audio-source-separation-learning")
output_folder_path = (
    workspace_path / "outputs" / "Dum Dum - comparison" / "raw" / "demucs"
)
model_cache_path = workspace_path / ".model-cache"

random.seed(0)
output_folder_path.mkdir(parents=True, exist_ok=True)

separator = DemucsSeparator(
    model="htdemucs",
    backend="mlx",
    device="mps",
    shifts=1,
    overlap=0.25,
    split=True,
    progress=True,
    cache_dir=model_cache_path,
)

separator.load()
separation_start_time = perf_counter()
mixture_audio, separated_stems = separator.infer(input_audio_path)
separation_seconds = perf_counter() - separation_start_time

vocal_audio = separated_stems["vocals"]
instrumental_from_added_stems = (
    separated_stems["drums"]
    + separated_stems["bass"]
    + separated_stems["other"]
)
instrumental_from_subtraction = mixture_audio - vocal_audio

added_stems_output_path = output_folder_path / "demucs_added_stems.wav"
subtraction_output_path = output_folder_path / "demucs_mixture_minus_vocals.wav"

save_audio(
    instrumental_from_added_stems,
    added_stems_output_path,
    separator.samplerate,
    clip="none",
    as_float=True,
)
save_audio(
    instrumental_from_subtraction,
    subtraction_output_path,
    separator.samplerate,
    clip="none",
    as_float=True,
)

difference_audio = instrumental_from_subtraction - instrumental_from_added_stems
mixture_root_mean_square = torch.sqrt(torch.mean(mixture_audio ** 2))
difference_root_mean_square = torch.sqrt(torch.mean(difference_audio ** 2))
difference_relative_decibels = 20 * torch.log10(
    difference_root_mean_square / mixture_root_mean_square
)

print("\nDEMUCS_COMPARISON_RESULT")
print(f"separation_seconds={separation_seconds:.3f}")
print(f"difference_relative_decibels={difference_relative_decibels.item():.3f}")
print(f"added_stems_output={added_stems_output_path}")
print(f"mixture_minus_vocals_output={subtraction_output_path}")

separator.close()
