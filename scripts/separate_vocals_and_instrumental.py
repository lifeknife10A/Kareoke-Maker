from pathlib import Path
import random
from time import perf_counter

import torch
from demucs_infer import DemucsSeparator
from demucs_infer.audio import save_audio


input_audio_path = Path("/Users/krish/Downloads/Dum Dum.mp3")
workspace_path = Path("/Users/krish/Github/audio-source-separation-learning")
output_folder_path = workspace_path / "outputs" / "Dum Dum - htdemucs"
model_cache_path = workspace_path / ".model-cache"

random.seed(0)

output_folder_path.mkdir(parents=True, exist_ok=True)
model_cache_path.mkdir(parents=True, exist_ok=True)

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

model_load_start_time = perf_counter()
separator.load()
model_load_seconds = perf_counter() - model_load_start_time

separation_start_time = perf_counter()
mixture_audio, separated_stems = separator.infer(input_audio_path)
separation_seconds = perf_counter() - separation_start_time

vocal_audio = separated_stems["vocals"]
instrumental_audio = (
    separated_stems["drums"]
    + separated_stems["bass"]
    + separated_stems["other"]
)
unassigned_residual_audio = mixture_audio - vocal_audio - instrumental_audio

vocal_output_path = output_folder_path / "vocals.wav"
instrumental_output_path = output_folder_path / "instrumental.wav"

save_start_time = perf_counter()
save_audio(
    vocal_audio,
    vocal_output_path,
    separator.samplerate,
    bits_per_sample=24,
)
save_audio(
    instrumental_audio,
    instrumental_output_path,
    separator.samplerate,
    bits_per_sample=24,
)
save_seconds = perf_counter() - save_start_time

total_seconds = model_load_seconds + separation_seconds + save_seconds
audio_duration_seconds = mixture_audio.shape[-1] / separator.samplerate

print("\nEXPERIMENT_RESULT")
print(f"model=htdemucs")
print(f"backend=mlx")
print(f"compute_device=mps")
print(f"model_sources={','.join(separator.sources)}")
print(f"sample_rate={separator.samplerate}")
print(f"audio_duration_seconds={audio_duration_seconds:.3f}")
print(f"model_load_seconds={model_load_seconds:.3f}")
print(f"separation_seconds={separation_seconds:.3f}")
print(f"save_seconds={save_seconds:.3f}")
print(f"total_seconds={total_seconds:.3f}")
print(f"processing_speed_realtime={audio_duration_seconds / separation_seconds:.3f}x")
print(f"vocal_peak={torch.max(torch.abs(vocal_audio)).item():.6f}")
print(f"instrumental_peak={torch.max(torch.abs(instrumental_audio)).item():.6f}")
mixture_root_mean_square = torch.sqrt(torch.mean(mixture_audio ** 2))
residual_root_mean_square = torch.sqrt(torch.mean(unassigned_residual_audio ** 2))
residual_relative_decibels = 20 * torch.log10(
    residual_root_mean_square / mixture_root_mean_square
)
print(f"mixture_root_mean_square={mixture_root_mean_square.item():.6f}")
print(f"residual_root_mean_square={residual_root_mean_square.item():.6f}")
print(f"residual_relative_decibels={residual_relative_decibels.item():.3f}")
print(f"vocal_output={vocal_output_path}")
print(f"instrumental_output={instrumental_output_path}")
print(f"model_cache={separator.cache_info()}")

separator.close()
