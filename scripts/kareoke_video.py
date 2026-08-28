#!/usr/bin/env python3

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from tqdm import tqdm
from yt_dlp import YoutubeDL


workspace_path = Path(__file__).resolve().parents[1]
python_path = Path(sys.executable).resolve()
instrumental_script_path = workspace_path / "scripts" / "kareoke.py"
karaoke_script_path = (
    workspace_path
    / "prototypes"
    / "phase2-karaoke"
    / "prototype_karaoke.py"
)


def find_environment_python(
    environment_path: Path,
    operating_system_name: str | None = None,
) -> Path:
    selected_operating_system = operating_system_name or os.name
    if selected_operating_system == "nt":
        return environment_path / "Scripts" / "python.exe"
    return environment_path / "bin" / "python"


timing_python_path = find_environment_python(
    workspace_path / ".timing-venv"
)
forced_alignment_script_path = (
    workspace_path
    / "prototypes"
    / "phase2-karaoke"
    / "force_align_lyrics.py"
)


def parse_arguments() -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser(
        prog="kareoke-video",
        description=(
            "Create one karaoke MP4 from a YouTube link and save it in "
            "Downloads."
        ),
    )
    argument_parser.add_argument(
        "youtube_url",
        help="YouTube link for the song.",
    )
    argument_parser.add_argument(
        "--output-directory",
        default=str(Path.home() / "Downloads"),
        help="Folder for the finished MP4. The default is Downloads.",
    )
    argument_parser.add_argument(
        "--whisper-model",
        default="small",
        help="Local Whisper model used for timing. The default is small.",
    )
    return argument_parser.parse_args()


def run_command(command: list[str]) -> None:
    subprocess.run(command, check=True)


def check_requirements() -> None:
    required_paths = [
        python_path,
        instrumental_script_path,
        karaoke_script_path,
        timing_python_path,
        forced_alignment_script_path,
    ]
    for required_path in required_paths:
        if not required_path.exists():
            raise FileNotFoundError(f"Required file is missing: {required_path}")

    for command_name in ["ffmpeg", "ffprobe"]:
        if shutil.which(command_name) is None:
            raise FileNotFoundError(
                f"Required terminal command is missing: {command_name}"
            )


def find_artist_in_description(description: str) -> str:
    if not description:
        return ""

    artist_pattern = re.compile(
        r"(?:singer|artist(?:\(s\))?|sung by|vocals)\s*:\s*(.+?)"
        r"(?=\s+(?:music|composer|lyrics|lyricist|movie|album|label|"
        r"director|producer)\s*:|[\r\n]|$)",
        flags=re.IGNORECASE,
    )
    artist_match = artist_pattern.search(description)
    if artist_match is None:
        return ""
    return artist_match.group(1).strip(" -|,")


def find_track_in_description(description: str) -> str:
    if not description:
        return ""

    track_match = re.search(
        r"^\s*track\s*:\s*(.+?)\s*$",
        description,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    if track_match is None:
        return ""
    return track_match.group(1).strip(" -|,")


def remove_video_labels(title: str) -> str:
    video_label_words = [
        "official",
        "lyric video",
        "lyrics video",
        "lyrical",
        "full song",
        "music video",
        "audio",
        "video",
        "album:",
        "4k",
        "hd",
    ]

    def clean_bracket(match: re.Match) -> str:
        bracket_text = match.group(0)
        normalized_bracket_text = bracket_text.casefold()
        if any(
            label_word in normalized_bracket_text
            for label_word in video_label_words
        ):
            return ""
        return bracket_text

    cleaned_title = re.sub(r"\([^)]*\)|\[[^]]*\]", clean_bracket, title)
    title_sections = [
        section.strip()
        for section in cleaned_title.split("|")
        if section.strip()
    ]
    if title_sections:
        cleaned_title = title_sections[0]

    cleaned_title = re.sub(
        r"\s*[-–—:]?\s*(?:official\s+)?"
        r"(?:music\s+video|lyric\s+video|lyrics\s+video|lyrical\s+video|"
        r"audio|video|full\s+song)\s*$",
        "",
        cleaned_title,
        flags=re.IGNORECASE,
    )
    cleaned_title = re.sub(r"\s+", " ", cleaned_title).strip(" -–—|_")
    return cleaned_title or title.strip()


def choose_song_metadata(video_information: dict) -> tuple[str, str]:
    raw_title = str(video_information.get("title") or "Song").strip()
    description = str(video_information.get("description") or "")
    song_title = str(
        video_information.get("track")
        or find_track_in_description(description)
        or raw_title
    ).strip()
    artist = str(
        video_information.get("artist")
        or video_information.get("album_artist")
        or ""
    ).strip()

    if not artist:
        artist = find_artist_in_description(description)

    song_title = remove_video_labels(song_title)

    title_sections = re.split(r"\s*[-–—]\s*", song_title, maxsplit=1)
    if len(title_sections) == 2:
        first_section, second_section = title_sections
        if artist and first_section.casefold() == artist.casefold():
            song_title = second_section
        elif not artist:
            artist = first_section.strip()
            song_title = second_section.strip()

    return song_title, artist


def create_safe_file_name(file_name: str) -> str:
    safe_file_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "-", file_name)
    safe_file_name = re.sub(r"\s+", " ", safe_file_name).strip(" .")
    windows_reserved_names = {
        "con",
        "prn",
        "aux",
        "nul",
        *(f"com{number}" for number in range(1, 10)),
        *(f"lpt{number}" for number in range(1, 10)),
    }
    if safe_file_name.casefold() in windows_reserved_names:
        safe_file_name += " Song"
    return safe_file_name[:180] or "Karaoke"


def choose_output_path(output_directory: Path, song_title: str) -> Path:
    output_directory.mkdir(parents=True, exist_ok=True)
    safe_song_title = create_safe_file_name(song_title)
    output_path = output_directory / f"{safe_song_title} – Karaoke.mp4"
    if not output_path.exists():
        return output_path

    copy_number = 2
    while True:
        output_path = output_directory / (
            f"{safe_song_title} – Karaoke ({copy_number}).mp4"
        )
        if not output_path.exists():
            return output_path
        copy_number += 1


def download_youtube_audio(
    youtube_url: str,
    temporary_directory: Path,
) -> tuple[Path, dict]:
    output_template = str(temporary_directory / "source.%(ext)s")
    download_options = {
        "format": "bestaudio/best",
        "noplaylist": True,
        "outtmpl": output_template,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "320",
            }
        ],
    }
    node_path = shutil.which("node")
    if node_path:
        download_options["js_runtimes"] = {
            "node": {"path": node_path},
        }

    with YoutubeDL(download_options) as youtube_downloader:
        video_information = youtube_downloader.extract_info(
            youtube_url,
            download=True,
        )

    downloaded_audio_path = temporary_directory / "source.mp3"
    if not downloaded_audio_path.exists():
        raise FileNotFoundError(
            "The YouTube audio download did not create the expected MP3."
        )
    return downloaded_audio_path, video_information


def remove_generated_sidecar_files(output_path: Path) -> None:
    for sidecar_path in [
        output_path.with_suffix(".ass"),
        output_path.with_suffix(".report.json"),
    ]:
        if sidecar_path.exists():
            sidecar_path.unlink()


def main() -> None:
    arguments = parse_arguments()
    check_requirements()
    output_directory = Path(
        arguments.output_directory
    ).expanduser().resolve()

    with tempfile.TemporaryDirectory(
        prefix="kareoke-video-"
    ) as temporary_folder:
        temporary_directory = Path(temporary_folder)

        with tqdm(
            total=4,
            unit="stage",
            dynamic_ncols=True,
            desc="Downloading song",
        ) as progress_bar:
            downloaded_audio_path, video_information = download_youtube_audio(
                arguments.youtube_url,
                temporary_directory,
            )
            song_title, artist = choose_song_metadata(video_information)
            video_identifier = create_safe_file_name(
                str(video_information.get("id") or "song")
            )
            print()
            print(f"Detected song title: {song_title}")
            if artist:
                print(f"Detected artist: {artist}")
            print(
                "Detected duration: "
                f"{float(video_information.get('duration') or 0):.1f} seconds"
            )
            progress_bar.update(1)

            progress_bar.set_description("Creating clean instrumental")
            vocal_output_path = (
                temporary_directory / f"{video_identifier}-vocals.wav"
            )
            run_command(
                [
                    str(python_path),
                    str(instrumental_script_path),
                    str(downloaded_audio_path),
                    "--vocals-output",
                    str(vocal_output_path),
                ]
            )
            instrumental_path = (
                temporary_directory / "source – Instrumental.mp3"
            )
            if not instrumental_path.exists():
                raise FileNotFoundError(
                    "The clean instrumental stage did not create its MP3."
                )
            progress_bar.update(1)

            progress_bar.set_description("Creating lyrics and video")
            output_path = choose_output_path(output_directory, song_title)
            run_command(
                [
                    str(python_path),
                    str(karaoke_script_path),
                    "--instrumental",
                    str(instrumental_path),
                    "--vocals",
                    str(vocal_output_path),
                    "--title",
                    song_title,
                    "--artist",
                    artist,
                    "--whisper-model",
                    arguments.whisper_model,
                    "--require-synced-lyrics",
                    "--output",
                    str(output_path),
                ]
            )
            progress_bar.update(1)

            progress_bar.set_description("Finalizing")
            remove_generated_sidecar_files(output_path)
            progress_bar.update(1)
            progress_bar.set_description("Complete")

    print()
    print(f"Karaoke video saved: {output_path}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nKareoke video cancelled.")
        raise SystemExit(130)
    except Exception as error:
        print(f"\nKareoke video failed: {error}")
        raise SystemExit(1)
