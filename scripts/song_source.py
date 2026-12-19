"""Shared file naming and single-song YouTube download."""

import re
import shutil
from pathlib import Path
from urllib.parse import urlsplit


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


def single_video_url(address: str) -> str:
    from yt_dlp.extractor.youtube import YoutubeIE
    from yt_dlp.utils import ExtractorError

    address_parts = urlsplit(address)
    host = address_parts.hostname or ""
    if address_parts.scheme not in ("https", "http") or not (
        host in ("youtube.com", "youtu.be") or host.endswith(".youtube.com")
    ):
        raise ValueError("Use a local file or a YouTube video link.")
    try:
        video_identifier = YoutubeIE.extract_id(address)
    except ExtractorError as error:
        raise ValueError("Select a single YouTube video to process.") from error
    return f"https://www.youtube.com/watch?v={video_identifier}"


def download_youtube_audio(
    youtube_url: str,
    temporary_directory: Path,
    convert_to_mp3: bool = True,
) -> tuple[Path, dict]:
    from yt_dlp import YoutubeDL

    output_template = str(temporary_directory / "source.%(ext)s")
    download_options = {
        "format": "bestaudio/best",
        "noplaylist": True,
        "outtmpl": output_template,
    }
    if convert_to_mp3:
        download_options["postprocessors"] = [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "320",
            }
        ]
    else:
        youtube_url = single_video_url(youtube_url)
        download_options["match_filter"] = reject_live_stream
    node_path = shutil.which("node")
    if node_path:
        download_options["js_runtimes"] = {"node": {"path": node_path}}

    with YoutubeDL(download_options) as downloader:
        information = downloader.extract_info(youtube_url, download=True)
        if not information or information.get("is_live"):
            raise ValueError("Choose a recorded song with available audio.")
        if convert_to_mp3:
            downloaded_path = temporary_directory / "source.mp3"
        else:
            downloaded_path = Path(downloader.prepare_filename(information))
    if not downloaded_path.is_file():
        raise FileNotFoundError("YouTube audio download failed.")
    return downloaded_path, information


def reject_live_stream(information, *, incomplete):
    if information.get("is_live"):
        return "Choose a recorded song instead of a live stream."
    return None
