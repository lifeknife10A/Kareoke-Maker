#!/usr/bin/env python3

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter


PROTOTYPE_DIRECTORY = Path(__file__).resolve().parent
WORK_DIRECTORY = PROTOTYPE_DIRECTORY / "work"
SOURCE_VIDEO_PATH = WORK_DIRECTORY / "source-lyric-video.mp4"
FRAME_DIRECTORY = WORK_DIRECTORY / "source-timing-frames"
TIMELINE_PATH = WORK_DIRECTORY / "source-ocr-timeline.tsv"


def extract_frames():
    FRAME_DIRECTORY.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(SOURCE_VIDEO_PATH),
        "-vf",
        "fps=1,crop=1280:220:0:0,scale=2560:440",
        str(FRAME_DIRECTORY / "frame-%04d.png"),
    ]
    subprocess.run(command, check=True)


def create_text_mask(frame_path):
    frame = np.array(Image.open(frame_path).convert("RGB"))
    red_channel = frame[:, :, 0].astype(np.int16)
    green_channel = frame[:, :, 1].astype(np.int16)
    blue_channel = frame[:, :, 2].astype(np.int16)

    yellow_pixels = (
        (red_channel > 160)
        & (green_channel > 120)
        & (blue_channel < 150)
        & ((np.minimum(red_channel, green_channel) - blue_channel) > 45)
    )
    red_pixels = (
        (red_channel > 140)
        & ((red_channel - np.maximum(green_channel, blue_channel)) > 45)
    )
    text_pixels = yellow_pixels | red_pixels

    mask = Image.fromarray((text_pixels * 255).astype(np.uint8), mode="L")
    mask = mask.filter(ImageFilter.MaxFilter(3))
    mask_path = frame_path.with_name("mask-" + frame_path.name)
    mask.save(mask_path)
    return mask_path


def read_text(mask_path):
    command = [
        "tesseract",
        str(mask_path),
        "stdout",
        "--psm",
        "6",
    ]
    completed_process = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True,
    )
    text = " ".join(completed_process.stdout.split())
    frame_number = int(mask_path.stem.split("-")[-1])
    second = frame_number - 1
    return second, text


def main():
    extract_frames()
    frame_paths = sorted(FRAME_DIRECTORY.glob("frame-*.png"))

    with ThreadPoolExecutor(max_workers=8) as executor:
        mask_paths = list(executor.map(create_text_mask, frame_paths))
        timeline_rows = list(executor.map(read_text, mask_paths))

    timeline_text = "\n".join(
        f"{second:03d}\t{text}" for second, text in timeline_rows if text
    )
    TIMELINE_PATH.write_text(timeline_text + "\n", encoding="utf-8")
    print(TIMELINE_PATH)


if __name__ == "__main__":
    main()
