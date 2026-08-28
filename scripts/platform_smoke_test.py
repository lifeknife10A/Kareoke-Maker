#!/usr/bin/env python3

import argparse
import importlib
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys


WORKSPACE_PATH = Path(__file__).resolve().parents[1]


def parse_arguments():
    argument_parser = argparse.ArgumentParser(
        description="Check that the karaoke pipeline is ready on this computer."
    )
    argument_parser.add_argument(
        "--skip-models",
        action="store_true",
        help="Skip downloaded-model checks, primarily for automated tests.",
    )
    return argument_parser.parse_args()


def find_environment_python(environment_path):
    if os.name == "nt":
        return environment_path / "Scripts" / "python.exe"
    return environment_path / "bin" / "python"


def find_environment_executable(environment_path, executable_name):
    if os.name == "nt":
        return environment_path / "Scripts" / f"{executable_name}.exe"
    return environment_path / "bin" / executable_name


def require_path(required_path, description):
    if not required_path.exists():
        raise FileNotFoundError(f"Missing {description}: {required_path}")


def require_command(command_name):
    command_path = shutil.which(command_name)
    if command_path is None:
        raise FileNotFoundError(
            f"Required command is not available in PATH: {command_name}"
        )
    return command_path


def require_python_modules(module_names):
    for module_name in module_names:
        importlib.import_module(module_name)


def main():
    arguments = parse_arguments()
    print("Operating system:", platform.platform())
    print("Processor architecture:", platform.machine())
    print("Main Python:", sys.executable)

    require_command("ffmpeg")
    require_command("ffprobe")
    node_path = shutil.which("node")
    if node_path is None:
        print(
            "Warning: Node.js was not found. YouTube downloads may require it."
        )

    require_python_modules(
        [
            "PIL",
            "indic_transliteration",
            "librosa",
            "mel_band_roformer",
            "numpy",
            "scipy",
            "soundfile",
            "tqdm",
            "yt_dlp",
        ]
    )

    separator_path = find_environment_executable(
        WORKSPACE_PATH / ".venv",
        "melband-roformer-infer",
    )
    timing_python_path = find_environment_python(
        WORKSPACE_PATH / ".timing-venv"
    )
    require_path(separator_path, "RoFormer runner")
    require_path(timing_python_path, "timing Python")

    subprocess.run(
        [
            str(timing_python_path),
            "-c",
            "import stable_whisper; import whisper",
        ],
        check=True,
    )

    if not arguments.skip_models:
        require_path(
            WORKSPACE_PATH
            / ".model-cache"
            / "melband-roformer"
            / "melband-roformer-kim-vocals"
            / "MelBandRoformer.ckpt",
            "primary RoFormer model",
        )
        require_path(
            WORKSPACE_PATH
            / ".model-cache"
            / "melband-roformer"
            / "roformer-model-melband-roformer-deux-by-becruily"
            / "becruily_deux.ckpt",
            "secondary RoFormer model",
        )

    if os.name == "nt":
        print(
            "Duet colors: optional Essentia stage unavailable on native "
            "Windows; the safe yellow style will be used."
        )
        print("Separation backend: PyTorch CPU")
    else:
        print("Separation backend: selected automatically for this platform")

    print("Karaoke pipeline compatibility check passed.")


if __name__ == "__main__":
    main()
