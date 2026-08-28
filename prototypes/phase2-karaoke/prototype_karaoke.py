#!/usr/bin/env python3

import argparse
import difflib
import hashlib
import json
import math
import os
import re
import subprocess
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None


VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720
VIDEO_FRAMES_PER_SECOND = 24
MAXIMUM_WORDS_PER_LINE = 8
MAXIMUM_CHARACTERS_PER_LINE = 38
AUTOMATIC_LINES_PER_PAGE = 3
KARAOKE_INITIAL_FONT_SIZE = 88
KARAOKE_MINIMUM_FONT_SIZE = 52
TOGETHER_HIGHLIGHT_COLOR = (255, 215, 0)
FEMALE_HIGHLIGHT_COLOR = (255, 105, 180)
MALE_HIGHLIGHT_COLOR = (30, 144, 255)

COMMON_HINDI_ROMANIZATIONS = {
    "और": "aur",
    "आहटें": "aahatein",
    "आयी": "aayi",
    "आसमाँ": "aasmaan",
    "इश्क़": "ishq",
    "का": "ka",
    "कब": "kab",
    "की": "ki",
    "के": "ke",
    "को": "ko",
    "कृष्ण": "krishna",
    "कुछ": "kuch",
    "गया": "gaya",
    "गिनीं": "gineen",
    "गीली": "geeli",
    "घंटा": "ghanta",
    "तुम": "tum",
    "तनहाइयाँ": "tanhaaiyaan",
    "दिए": "diye",
    "नहीं": "nahin",
    "बहुत": "bahut",
    "बहलाइया": "behlaaiya",
    "बाजे": "baje",
    "में": "mein",
    "मैं": "main",
    "मैंने": "maine",
    "मनवाइया": "manvaaiya",
    "मौसम": "mausam",
    "मुझे": "mujhe",
    "यह": "yeh",
    "ये": "ye",
    "वह": "woh",
    "शिव": "shiv",
    "श्री": "shri",
    "साईं": "sai",
    "से": "se",
    "था": "tha",
    "हाए": "haaye",
    "है": "hai",
    "हैं": "hain",
    "हम": "hum",
    "हुए": "hue",
    "जहाँ": "jahaan",
    "जाऊंगा": "jaunga",
    "कोई": "koi",
    "गई": "gayi",
    "गयी": "gayi",
    "रू-ब-रू": "rubaru",
    "रूसे": "roose",
    "वाली": "waali",
    "ज़मीं": "zameen",
    "सीली": "seeli",
    "सूफ़ी": "sufi",
    "चला": "chala",
    "छेड़": "chhed",
    "ॐ": "om",
}

HINDI_PHONETIC_TRANSLITERATOR = None
PROTOTYPE_DIRECTORY = Path(__file__).resolve().parent
WORKSPACE_PATH = PROTOTYPE_DIRECTORY.parent.parent


def find_environment_python(
    environment_path,
    operating_system_name=None,
):
    selected_operating_system = operating_system_name or os.name
    if selected_operating_system == "nt":
        return environment_path / "Scripts" / "python.exe"
    return environment_path / "bin" / "python"


TIMING_PYTHON_PATH = find_environment_python(
    WORKSPACE_PATH / ".timing-venv"
)
FORCED_ALIGNMENT_SCRIPT_PATH = PROTOTYPE_DIRECTORY / "force_align_lyrics.py"
VOICE_PYTHON_PATH = find_environment_python(
    WORKSPACE_PATH / ".voice-venv"
)
VOICE_CLASSIFIER_SCRIPT_PATH = (
    PROTOTYPE_DIRECTORY / "classify_singing_voices.py"
)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Create one local karaoke MP4 prototype."
    )
    parser.add_argument("--instrumental", required=True)
    parser.add_argument("--vocals")
    parser.add_argument("--title", required=True)
    parser.add_argument("--artist", default="")
    parser.add_argument("--timed-lyrics-file")
    parser.add_argument("--output")
    parser.add_argument("--whisper-model", default="small")
    parser.add_argument(
        "--require-synced-lyrics",
        action="store_true",
        help="Stop instead of publishing a Whisper-only lyric draft.",
    )
    return parser.parse_args()


def get_audio_duration(audio_path):
    command = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    completed_process = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
    )
    return float(completed_process.stdout.strip())


def normalize_text(text):
    normalized_text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(
        character
        for character in normalized_text
        if character.isalnum() or character.isspace()
    )


def text_similarity(first_text, second_text):
    return difflib.SequenceMatcher(
        None,
        normalize_text(first_text),
        normalize_text(second_text),
    ).ratio()


def text_contains_devanagari(text):
    return any("\u0900" <= character <= "\u097f" for character in text)


def get_record_lyrics(record):
    return record.get("syncedLyrics") or record.get("plainLyrics") or ""


def record_has_synchronized_lyrics(record):
    return bool(record.get("lyricsfile") or record.get("syncedLyrics"))


def convert_hindi_phonetics_to_roman(phonetic_text):
    replacements = [
        ("t͡ʃʰ", "chh"),
        ("d͡ʒʱ", "JH"),
        ("t͡ʃ", "ch"),
        ("d͡ʒ", "J"),
        ("b̤", "bh"),
        ("d̤", "dh"),
        ("ɡ̤", "gh"),
        ("ãː", "aan"),
        ("ẽː", "en"),
        ("ĩː", "in"),
        ("ũː", "un"),
        ("õː", "on"),
        ("aːe", "aaye"),
        ("kʰ", "kh"),
        ("ɡʱ", "gh"),
        ("tʰ", "th"),
        ("dʱ", "dh"),
        ("ʈʰ", "th"),
        ("ɖʱ", "dh"),
        ("pʰ", "ph"),
        ("bʱ", "bh"),
        ("aː", "aa"),
        ("iː", "i"),
        ("uː", "u"),
        ("eː", "e"),
        ("oː", "o"),
        ("æː", "ai"),
        ("ɦ", "h"),
        ("ʃ", "sh"),
        ("ʂ", "sh"),
        ("x", "kh"),
        ("q", "q"),
        ("ɡ", "g"),
        ("ɽ", "d"),
        ("ɖ", "d"),
        ("ʈ", "t"),
        ("ɳ", "n"),
        ("ɲ", "ny"),
        ("ŋ", "ng"),
        ("j", "y"),
        ("ə", "a"),
        ("ɪ", "i"),
        ("ʊ", "u"),
        ("ɔ", "o"),
        ("̃", "n"),
        ("ː", ""),
    ]

    roman_text = phonetic_text
    for phonetic_value, roman_value in replacements:
        roman_text = roman_text.replace(phonetic_value, roman_value)
    roman_text = roman_text.replace("JH", "jh").replace("J", "j")
    return roman_text


def romanize_hindi_word(devanagari_word):
    if devanagari_word in COMMON_HINDI_ROMANIZATIONS:
        return COMMON_HINDI_ROMANIZATIONS[devanagari_word]

    global HINDI_PHONETIC_TRANSLITERATOR
    try:
        import epitran

        if HINDI_PHONETIC_TRANSLITERATOR is None:
            HINDI_PHONETIC_TRANSLITERATOR = epitran.Epitran("hin-Deva")
        phonetic_word = HINDI_PHONETIC_TRANSLITERATOR.transliterate(
            devanagari_word
        )
        roman_word = convert_hindi_phonetics_to_roman(phonetic_word)
    except (ImportError, RuntimeError):
        roman_word = ""

    if not roman_word:
        try:
            from indic_transliteration import sanscript
            from indic_transliteration.sanscript import transliterate
        except ImportError as error:
            raise RuntimeError(
                "Hindi lyrics were found, but no local Hindi "
                "transliterator is installed."
            ) from error

        roman_word = transliterate(
            devanagari_word,
            sanscript.DEVANAGARI,
            sanscript.OPTITRANS,
        )
        roman_word = sanscript.SCHEMES[
            sanscript.OPTITRANS
        ].to_lay_indian(roman_word)
        roman_word = re.sub(r"m(?=(?:t|th|d|dh))", "n", roman_word)
        roman_word = re.sub(r"m(?=(?:k|kh|g|gh))", "n", roman_word)

    last_character = devanagari_word[-1]
    last_character_is_consonant = (
        "\u0915" <= last_character <= "\u0939"
        or "\u0958" <= last_character <= "\u095f"
    )
    if last_character_is_consonant and roman_word.endswith("a"):
        roman_word = roman_word[:-1]

    return roman_word


def romanize_inline_hindi_text(text):
    devanagari_word_pattern = re.compile(
        r"[\u0900-\u097f]+(?:[-–—][\u0900-\u097f]+)*"
    )
    return devanagari_word_pattern.sub(
        lambda match: romanize_hindi_word(match.group(0)),
        text,
    )


def romanize_hindi_text(lyrics_text):
    if not text_contains_devanagari(lyrics_text):
        return lyrics_text, False

    romanized_text = romanize_inline_hindi_text(lyrics_text)
    romanized_lines = []
    for line in romanized_text.splitlines():
        timestamp_match = re.match(r"(\[[^]]+\]\s*)?(.*)", line)
        line_prefix = timestamp_match.group(1) or ""
        line_text = timestamp_match.group(2)
        first_letter_match = re.search(r"[A-Za-z]", line_text)
        if first_letter_match:
            letter_index = first_letter_match.start()
            line_text = (
                line_text[:letter_index]
                + line_text[letter_index].upper()
                + line_text[letter_index + 1 :]
            )
        romanized_lines.append(line_prefix + line_text)

    return "\n".join(romanized_lines), True


def romanize_karaoke_lines(karaoke_lines):
    lyrics_were_romanized = False

    for karaoke_line in karaoke_lines:
        line_was_romanized = False
        for word in karaoke_line["words"]:
            original_word = word["text"]
            romanized_word = romanize_inline_hindi_text(original_word)
            if romanized_word != original_word:
                lyrics_were_romanized = True
                line_was_romanized = True
                word["text"] = romanized_word

        if line_was_romanized and karaoke_line["words"]:
            first_word = karaoke_line["words"][0]["text"]
            first_letter_match = re.search(r"[A-Za-z]", first_word)
            if first_letter_match:
                letter_index = first_letter_match.start()
                karaoke_line["words"][0]["text"] = (
                    first_word[:letter_index]
                    + first_word[letter_index].upper()
                    + first_word[letter_index + 1 :]
                )

    return lyrics_were_romanized


def normalize_alignment_text(text):
    romanized_text, _ = romanize_hindi_text(text)
    return normalize_text(romanized_text)


def search_lrclib(title, artist, duration):
    query_values = {"track_name": title}
    artist_is_known = should_display_artist(artist)
    if artist_is_known:
        query_values["artist_name"] = artist
    query_parameters = urllib.parse.urlencode(query_values)
    request = urllib.request.Request(
        "https://lrclib.net/api/search?" + query_parameters,
        headers={"User-Agent": "KrishnaKaraokePrototype/0.1"},
    )

    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            records = json.load(response)
    except Exception as error:
        print("LRCLIB lookup failed:", error)
        return None, None

    best_record = None
    best_details = None
    best_rejected_details = None

    for record in records:
        title_score = text_similarity(title, record.get("trackName", ""))
        if artist_is_known:
            artist_score = text_similarity(
                artist,
                record.get("artistName", ""),
            )
        else:
            artist_score = 1.0
        record_duration = float(record.get("duration") or 0)
        duration_difference = abs(duration - record_duration)
        duration_score = max(0.0, 1.0 - duration_difference / 20.0)

        if artist_is_known:
            total_score = (
                title_score * 0.40
                + artist_score * 0.35
                + duration_score * 0.25
            )
        else:
            total_score = title_score * 0.65 + duration_score * 0.35

        record_lyrics = get_record_lyrics(record)
        lyrics_are_devanagari = text_contains_devanagari(record_lyrics)
        lyrics_are_latin = bool(record_lyrics) and not lyrics_are_devanagari
        selection_score = total_score
        if lyrics_are_latin:
            selection_score += 0.03
        if record.get("syncedLyrics"):
            selection_score += 0.01
        if record.get("lyricsfile"):
            selection_score += 0.02

        details = {
            "total_score": round(total_score, 4),
            "selection_score": round(selection_score, 4),
            "title_score": round(title_score, 4),
            "artist_score": round(artist_score, 4),
            "duration_difference": round(duration_difference, 3),
            "lyrics_script": (
                "latin"
                if lyrics_are_latin
                else "devanagari"
                if lyrics_are_devanagari
                else "none"
            ),
        }

        acceptable_match = (
            details["title_score"] >= 0.70
            and (
                not artist_is_known
                or details["artist_score"] >= 0.50
            )
            and details["duration_difference"] <= 20.0
            and details["total_score"] >= 0.65
        )

        if acceptable_match:
            if (
                best_details is None
                or selection_score > best_details["selection_score"]
            ):
                best_record = record
                best_details = details
        elif (
            best_rejected_details is None
            or total_score > best_rejected_details["total_score"]
        ):
            best_rejected_details = details

    if best_record is None:
        return None, best_rejected_details

    return best_record, best_details


def run_whisper(vocals_path, work_directory, whisper_model):
    whisper_json_path = work_directory / (vocals_path.stem + ".json")
    if whisper_json_path.exists():
        print("Using cached Whisper word timings:", whisper_json_path)
        return whisper_json_path

    command = [
        str(TIMING_PYTHON_PATH),
        "-m",
        "whisper",
        str(vocals_path),
        "--model",
        whisper_model,
        "--model_dir",
        str(WORKSPACE_PATH / ".model-cache" / "whisper"),
        "--device",
        "cpu",
        "--output_dir",
        str(work_directory),
        "--output_format",
        "json",
        "--word_timestamps",
        "True",
        "--verbose",
        "False",
    ]
    subprocess.run(command, check=True)
    return whisper_json_path


def load_whisper_data(whisper_json_path):
    with whisper_json_path.open("r", encoding="utf-8") as input_file:
        whisper_data = json.load(input_file)

    whisper_words = []
    whisper_lines = []

    for segment in whisper_data.get("segments", []):
        segment_words = []
        for word in segment.get("words", []):
            word_text = word.get("word", "").strip()
            if not word_text:
                continue
            timed_word = {
                "text": word_text,
                "start": float(word["start"]),
                "end": float(word["end"]),
            }
            whisper_words.append(timed_word)
            segment_words.append(timed_word)

        for word_index in range(0, len(segment_words), MAXIMUM_WORDS_PER_LINE):
            word_group = segment_words[
                word_index : word_index + MAXIMUM_WORDS_PER_LINE
            ]
            if word_group:
                whisper_lines.append(create_line_from_words(word_group))

    return whisper_words, whisper_lines


def parse_synced_lyrics(synced_lyrics):
    lyric_lines = []
    timestamp_pattern = re.compile(
        r"\[(\d+):(\d+(?:\.\d+)?)\]\s*(.*)"
    )

    for raw_line in synced_lyrics.splitlines():
        match = timestamp_pattern.match(raw_line.strip())
        if not match:
            continue
        minute_value = int(match.group(1))
        second_value = float(match.group(2))
        lyric_text = match.group(3).strip()
        if not lyric_text:
            continue
        lyric_lines.append(
            {
                "start": minute_value * 60 + second_value,
                "text": lyric_text,
            }
        )

    return lyric_lines


def parse_lyricsfile(lyricsfile_text):
    try:
        import yaml
    except ImportError as error:
        raise RuntimeError(
            "PyYAML is required for LRCLIB Lyricsfile support."
        ) from error

    lyricsfile_data = yaml.safe_load(lyricsfile_text)
    if not isinstance(lyricsfile_data, dict):
        raise ValueError("LRCLIB Lyricsfile must contain a YAML mapping.")
    if str(lyricsfile_data.get("version")) != "1.0":
        raise ValueError("Unsupported LRCLIB Lyricsfile version.")

    lyric_lines = []
    for line_data in lyricsfile_data.get("lines") or []:
        lyric_text = str(line_data.get("text") or "").strip()
        if not lyric_text:
            continue

        line_start = float(line_data["start_ms"]) / 1000.0
        line_end_milliseconds = line_data.get("end_ms")
        lyric_line = {
            "start": line_start,
            "text": lyric_text,
        }
        if line_end_milliseconds is not None:
            lyric_line["end"] = float(line_end_milliseconds) / 1000.0

        synchronized_words = []
        for word_data in line_data.get("words") or []:
            word_text = str(word_data.get("text") or "").strip()
            if not word_text:
                continue
            word_start = float(word_data["start_ms"]) / 1000.0
            word_end_milliseconds = word_data.get("end_ms")
            if word_end_milliseconds is None:
                word_end = word_start + 0.20
            else:
                word_end = float(word_end_milliseconds) / 1000.0
            synchronized_words.append(
                {
                    "text": word_text,
                    "start": word_start,
                    "end": word_end,
                }
            )
        if synchronized_words:
            lyric_line["words"] = synchronized_words

        lyric_lines.append(lyric_line)

    return lyric_lines


def choose_alignment_language(lyric_lines, lyricsfile_text=""):
    all_lyric_text = " ".join(
        lyric_line["text"] for lyric_line in lyric_lines
    )
    if text_contains_devanagari(all_lyric_text):
        return "Hindi"

    if lyricsfile_text:
        try:
            import yaml

            lyricsfile_data = yaml.safe_load(lyricsfile_text)
            metadata = lyricsfile_data.get("metadata") or {}
            language = str(metadata.get("language") or "").strip()
            if language:
                return language
        except Exception:
            pass

    return "English"


def lyric_lines_have_word_timing(lyric_lines):
    return bool(lyric_lines) and all(
        bool(lyric_line.get("words")) for lyric_line in lyric_lines
    )


def separate_repeated_hyphen_words(lyric_text):
    output_words = []
    for lyric_word in lyric_text.split():
        repeated_word_match = re.fullmatch(
            r"(.+?)[-\u2013\u2014]\1([,.;:!?\u0964\u2026]*)",
            lyric_word,
        )
        if repeated_word_match:
            repeated_word = repeated_word_match.group(1)
            trailing_punctuation = repeated_word_match.group(2)
            output_words.extend(
                [
                    repeated_word,
                    repeated_word + trailing_punctuation,
                ]
            )
        else:
            output_words.append(lyric_word)
    return " ".join(output_words)


def validate_word_timed_lines(karaoke_lines):
    for line_index, karaoke_line in enumerate(karaoke_lines):
        line_start = float(karaoke_line["start"])
        line_end = float(karaoke_line["end"])
        timed_words = karaoke_line.get("words") or []

        if line_end <= line_start or not timed_words:
            raise RuntimeError(
                f"Line {line_index + 1} has unreliable word timing."
            )

        previous_word_end = line_start
        for word_index, timed_word in enumerate(timed_words):
            word_start = float(timed_word["start"])
            word_end = float(timed_word["end"])
            word_duration = word_end - word_start
            maximum_word_duration = max(
                6.0,
                (line_end - line_start) * 0.8,
            )

            word_is_valid = (
                word_duration >= 0.04
                and word_duration <= maximum_word_duration
                and word_start >= line_start - 0.25
                and word_end <= line_end + 0.25
                and word_start >= previous_word_end - 0.05
            )
            if not word_is_valid:
                raise RuntimeError(
                    "Line "
                    f"{line_index + 1}, word {word_index + 1} has "
                    "unreliable word timing."
                )
            previous_word_end = word_end


def get_highlight_color(voice_role):
    if voice_role == "female":
        return FEMALE_HIGHLIGHT_COLOR
    if voice_role == "male":
        return MALE_HIGHLIGHT_COLOR
    return TOGETHER_HIGHLIGHT_COLOR


def apply_duet_voice_analysis(karaoke_lines, voice_analysis):
    duet_was_detected = bool(voice_analysis.get("is_duet"))
    line_results = voice_analysis.get("line_results") or []

    for line_index, karaoke_line in enumerate(karaoke_lines):
        voice_role = "solo"
        if duet_was_detected and line_index < len(line_results):
            voice_role = line_results[line_index].get(
                "voice_role",
                "together_or_uncertain",
            )

        karaoke_line["voice_role"] = voice_role
        karaoke_line["highlight_color"] = get_highlight_color(voice_role)

    return duet_was_detected


def analyze_duet_singing_voices(
    karaoke_lines,
    vocals_path,
    work_directory,
):
    default_analysis = {
        "is_duet": False,
        "status": "solo_or_unconfirmed",
        "line_results": [],
    }
    if vocals_path is None:
        return default_analysis
    if not VOICE_PYTHON_PATH.exists():
        print(
            "Duet analysis unavailable; using normal yellow highlighting. "
            f"Missing: {VOICE_PYTHON_PATH}"
        )
        return default_analysis
    if not VOICE_CLASSIFIER_SCRIPT_PATH.exists():
        print(
            "Duet analysis unavailable; using normal yellow highlighting. "
            f"Missing: {VOICE_CLASSIFIER_SCRIPT_PATH}"
        )
        return default_analysis

    line_windows = [
        {
            "line_index": line_index,
            "start": float(karaoke_line["start"]),
            "end": float(karaoke_line["end"]),
        }
        for line_index, karaoke_line in enumerate(karaoke_lines)
    ]
    analysis_identity = json.dumps(
        {
            "audio": str(vocals_path.resolve()),
            "audio_size": vocals_path.stat().st_size,
            "lines": line_windows,
            "classifier": "essentia-discogs-effnet-gender-v1",
        },
        sort_keys=True,
    )
    analysis_hash = hashlib.sha256(
        analysis_identity.encode("utf-8")
    ).hexdigest()[:16]
    input_path = work_directory / f"voice-analysis-{analysis_hash}.input.json"
    output_path = work_directory / f"voice-analysis-{analysis_hash}.json"

    if not output_path.exists():
        input_path.write_text(
            json.dumps(line_windows, indent=2) + "\n",
            encoding="utf-8",
        )
        try:
            subprocess.run(
                [
                    str(VOICE_PYTHON_PATH),
                    str(VOICE_CLASSIFIER_SCRIPT_PATH),
                    "--audio",
                    str(vocals_path),
                    "--lines",
                    str(input_path),
                    "--output",
                    str(output_path),
                ],
                check=True,
            )
        except subprocess.CalledProcessError as error:
            print(
                "Duet analysis failed; using normal yellow highlighting:",
                error,
            )
            return default_analysis
    else:
        print("Using cached duet voice analysis:", output_path)

    try:
        with output_path.open("r", encoding="utf-8") as input_file:
            voice_analysis = json.load(input_file)
    except (OSError, json.JSONDecodeError) as error:
        print(
            "Duet analysis was unreadable; using normal yellow "
            "highlighting:",
            error,
        )
        return default_analysis

    return voice_analysis


def calculate_alignment_confidence(karaoke_lines):
    word_probabilities = [
        float(timed_word["probability"])
        for karaoke_line in karaoke_lines
        for timed_word in karaoke_line.get("words", [])
        if timed_word.get("probability") is not None
    ]
    if not word_probabilities:
        return 0.0

    average_probability = sum(word_probabilities) / len(word_probabilities)
    return max(0.0, min(1.0, average_probability))


def force_align_lyric_lines(
    lyric_lines,
    vocals_path,
    work_directory,
    whisper_model,
    audio_duration,
    lyricsfile_text="",
):
    if not TIMING_PYTHON_PATH.exists():
        raise FileNotFoundError(
            "The local forced-alignment environment is missing: "
            f"{TIMING_PYTHON_PATH}"
        )
    if not FORCED_ALIGNMENT_SCRIPT_PATH.exists():
        raise FileNotFoundError(FORCED_ALIGNMENT_SCRIPT_PATH)

    input_segments = []
    for line_index, lyric_line in enumerate(lyric_lines):
        line_start = float(lyric_line["start"])
        if lyric_line.get("end") is not None:
            line_end = float(lyric_line["end"])
        elif line_index + 1 < len(lyric_lines):
            line_end = float(lyric_lines[line_index + 1]["start"]) - 0.05
        else:
            line_end = min(audio_duration, line_start + 8.0)

        input_segments.append(
            {
                "start": line_start,
                "end": line_end,
                "text": separate_repeated_hyphen_words(
                    lyric_line["text"]
                ),
            }
        )

    alignment_language = choose_alignment_language(
        lyric_lines,
        lyricsfile_text,
    )
    alignment_identity = json.dumps(
        {
            "audio": str(vocals_path.resolve()),
            "audio_size": vocals_path.stat().st_size,
            "model": whisper_model,
            "language": alignment_language,
            "segments": input_segments,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    alignment_hash = hashlib.sha256(
        alignment_identity.encode("utf-8")
    ).hexdigest()[:16]
    input_path = work_directory / f"forced-alignment-{alignment_hash}.input.json"
    output_path = work_directory / f"forced-alignment-{alignment_hash}.json"

    if not output_path.exists():
        input_path.write_text(
            json.dumps(input_segments, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        subprocess.run(
            [
                str(TIMING_PYTHON_PATH),
                str(FORCED_ALIGNMENT_SCRIPT_PATH),
                "--audio",
                str(vocals_path),
                "--segments",
                str(input_path),
                "--output",
                str(output_path),
                "--model",
                whisper_model,
                "--language",
                alignment_language,
            ],
            check=True,
        )
    else:
        print("Using cached forced word timings:", output_path)

    with output_path.open("r", encoding="utf-8") as input_file:
        aligned_data = json.load(input_file)

    if len(aligned_data) != len(input_segments):
        raise RuntimeError(
            "Forced alignment returned an incomplete set of lyric lines."
        )

    aligned_lines = []
    for input_segment, aligned_line in zip(
        input_segments,
        aligned_data,
        strict=True,
    ):
        timed_words = aligned_line.get("words") or []
        if not timed_words:
            raise RuntimeError(
                "Forced alignment could not time every lyric line."
            )
        for word_group in split_timed_words_into_balanced_lines(
            timed_words
        ):
            if word_group:
                aligned_lines.append(create_line_from_words(word_group))

    validate_word_timed_lines(aligned_lines)
    return aligned_lines


def create_line_from_words(timed_words):
    return {
        "start": timed_words[0]["start"],
        "end": timed_words[-1]["end"],
        "words": timed_words,
    }


def split_timed_words_into_balanced_lines(timed_words):
    if not timed_words:
        return []

    for line_count in range(1, len(timed_words) + 1):
        minimum_words_per_line = len(timed_words) // line_count
        lines_with_extra_word = len(timed_words) % line_count
        balanced_lines = []
        word_index = 0

        for line_index in range(line_count):
            line_word_count = minimum_words_per_line
            if line_index < lines_with_extra_word:
                line_word_count += 1
            balanced_lines.append(
                timed_words[word_index : word_index + line_word_count]
            )
            word_index += line_word_count

        line_lengths_are_safe = all(
            len(line) <= MAXIMUM_WORDS_PER_LINE
            and len(" ".join(word["text"] for word in line))
            <= MAXIMUM_CHARACTERS_PER_LINE
            for line in balanced_lines
        )
        if line_lengths_are_safe:
            return balanced_lines

    return [[word] for word in timed_words]


def load_timed_lyrics(timed_lyrics_path):
    with timed_lyrics_path.open("r", encoding="utf-8") as input_file:
        timed_lyrics = json.load(input_file)

    karaoke_lines = []
    for timed_lyric in timed_lyrics:
        line_start = float(timed_lyric["start"])
        line_end = float(timed_lyric["end"])
        lyric_words = timed_lyric["text"].strip().split()
        timed_words = distribute_words(
            lyric_words,
            [],
            line_start,
            line_end,
        )

        for word_group in split_timed_words_into_balanced_lines(timed_words):
            if word_group:
                karaoke_line = create_line_from_words(word_group)
                karaoke_line["display_group"] = timed_lyric.get("group")
                karaoke_lines.append(karaoke_line)

    return karaoke_lines


def distribute_words(lyric_words, detected_words, line_start, line_end):
    if not lyric_words:
        return []

    available_duration = max(0.3, line_end - line_start)
    detected_word_count = len(detected_words)
    lyric_word_count = len(lyric_words)
    word_start_times = []

    if detected_word_count >= 2:
        for lyric_word_index in range(lyric_word_count):
            if lyric_word_count == 1:
                detected_word_index = 0
            else:
                position = lyric_word_index / (lyric_word_count - 1)
                detected_word_index = round(position * (detected_word_count - 1))
            word_start_times.append(detected_words[detected_word_index]["start"])
    else:
        character_weights = [max(1, len(word)) for word in lyric_words]
        total_weight = sum(character_weights)
        elapsed_weight = 0
        for character_weight in character_weights:
            word_start_times.append(
                line_start + available_duration * elapsed_weight / total_weight
            )
            elapsed_weight += character_weight

    word_start_times[0] = line_start
    for word_index in range(1, len(word_start_times)):
        word_start_times[word_index] = max(
            word_start_times[word_index],
            word_start_times[word_index - 1] + 0.04,
        )

    timed_words = []
    for word_index, lyric_word in enumerate(lyric_words):
        word_start = min(word_start_times[word_index], line_end - 0.04)
        if word_index + 1 < len(word_start_times):
            word_end = word_start_times[word_index + 1]
        else:
            word_end = line_end
        word_end = min(line_end, max(word_start + 0.08, word_end))
        timed_words.append(
            {
                "text": lyric_word,
                "start": word_start,
                "end": word_end,
            }
        )

    return timed_words


def align_synced_lyrics(lyric_lines, whisper_words, audio_duration):
    aligned_lines = []
    lines_with_detected_words = 0

    for line_index, lyric_line in enumerate(lyric_lines):
        line_start = lyric_line["start"]
        if lyric_line.get("end") is not None:
            line_end = lyric_line["end"]
        elif line_index + 1 < len(lyric_lines):
            line_end = lyric_lines[line_index + 1]["start"] - 0.05
        else:
            line_end = min(audio_duration, line_start + 8.0)

        synchronized_words = lyric_line.get("words") or []
        if synchronized_words:
            lines_with_detected_words += 1
            timed_words = synchronized_words
        else:
            lyric_words = lyric_line["text"].split()
            detected_words = [
                word
                for word in whisper_words
                if line_start
                <= (word["start"] + word["end"]) / 2
                < line_end
            ]
            if detected_words:
                lines_with_detected_words += 1

            timed_words = distribute_words(
                lyric_words,
                detected_words,
                line_start,
                line_end,
            )

        for word_group in split_timed_words_into_balanced_lines(timed_words):
            if word_group:
                aligned_lines.append(create_line_from_words(word_group))

    if not lyric_lines:
        alignment_confidence = 0.0
    else:
        alignment_confidence = lines_with_detected_words / len(lyric_lines)

    return aligned_lines, alignment_confidence


def align_plain_lyrics(plain_lyrics, whisper_words):
    lyric_line_words = []
    flattened_lyric_words = []

    for raw_line in plain_lyrics.splitlines():
        line_words = raw_line.strip().split()
        if not line_words:
            continue
        lyric_line_words.append(line_words)
        flattened_lyric_words.extend(line_words)

    normalized_lyric_words = [
        normalize_alignment_text(word) for word in flattened_lyric_words
    ]
    normalized_whisper_words = [
        normalize_alignment_text(word["text"]) for word in whisper_words
    ]

    sequence_matcher = difflib.SequenceMatcher(
        None,
        normalized_lyric_words,
        normalized_whisper_words,
        autojunk=False,
    )
    matched_word_indexes = {}

    for operation, lyric_start, lyric_end, whisper_start, whisper_end in sequence_matcher.get_opcodes():
        if operation != "equal":
            continue
        equal_word_count = min(
            lyric_end - lyric_start,
            whisper_end - whisper_start,
        )
        for word_offset in range(equal_word_count):
            matched_word_indexes[lyric_start + word_offset] = whisper_start + word_offset

    if not flattened_lyric_words:
        return [], 0.0

    alignment_confidence = len(matched_word_indexes) / len(flattened_lyric_words)
    if not matched_word_indexes:
        return [], alignment_confidence

    matched_lyric_indexes = sorted(matched_word_indexes)
    timed_lyric_words = []

    for lyric_word_index, lyric_word in enumerate(flattened_lyric_words):
        if lyric_word_index in matched_word_indexes:
            whisper_word_index = matched_word_indexes[lyric_word_index]
            word_start = whisper_words[whisper_word_index]["start"]
            word_end = whisper_words[whisper_word_index]["end"]
        else:
            earlier_indexes = [
                index for index in matched_lyric_indexes if index < lyric_word_index
            ]
            later_indexes = [
                index for index in matched_lyric_indexes if index > lyric_word_index
            ]

            if earlier_indexes and later_indexes:
                earlier_index = earlier_indexes[-1]
                later_index = later_indexes[0]
                earlier_time = whisper_words[
                    matched_word_indexes[earlier_index]
                ]["start"]
                later_time = whisper_words[
                    matched_word_indexes[later_index]
                ]["start"]
                position_ratio = (
                    (lyric_word_index - earlier_index)
                    / (later_index - earlier_index)
                )
                word_start = earlier_time + (later_time - earlier_time) * position_ratio
            elif earlier_indexes:
                earlier_index = earlier_indexes[-1]
                earlier_time = whisper_words[
                    matched_word_indexes[earlier_index]
                ]["end"]
                word_start = earlier_time + 0.35 * (lyric_word_index - earlier_index)
            else:
                later_index = later_indexes[0]
                later_time = whisper_words[
                    matched_word_indexes[later_index]
                ]["start"]
                word_start = max(
                    0.0,
                    later_time - 0.35 * (later_index - lyric_word_index),
                )
            word_end = word_start + 0.30

        if timed_lyric_words:
            word_start = max(word_start, timed_lyric_words[-1]["start"] + 0.04)
            word_end = max(word_end, word_start + 0.08)

        timed_lyric_words.append(
            {
                "text": lyric_word,
                "start": word_start,
                "end": word_end,
            }
        )

    for word_index in range(len(timed_lyric_words) - 1):
        timed_lyric_words[word_index]["end"] = max(
            timed_lyric_words[word_index]["start"] + 0.08,
            timed_lyric_words[word_index + 1]["start"],
        )

    aligned_lines = []
    flattened_word_index = 0
    for line_words in lyric_line_words:
        line_word_count = len(line_words)
        timed_line_words = timed_lyric_words[
            flattened_word_index : flattened_word_index + line_word_count
        ]
        flattened_word_index += line_word_count

        for word_group in split_timed_words_into_balanced_lines(
            timed_line_words
        ):
            if word_group:
                aligned_lines.append(create_line_from_words(word_group))

    return aligned_lines, alignment_confidence


def format_ass_time(seconds):
    seconds = max(0.0, seconds)
    whole_seconds = int(seconds)
    centiseconds = int(round((seconds - whole_seconds) * 100))
    if centiseconds == 100:
        whole_seconds += 1
        centiseconds = 0
    hours = whole_seconds // 3600
    minutes = (whole_seconds % 3600) // 60
    remaining_seconds = whole_seconds % 60
    return f"{hours}:{minutes:02d}:{remaining_seconds:02d}.{centiseconds:02d}"


def escape_ass_text(text):
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


def contains_devanagari(karaoke_lines):
    for karaoke_line in karaoke_lines:
        for word in karaoke_line["words"]:
            for character in word["text"]:
                if "\u0900" <= character <= "\u097f":
                    return True
    return False


def write_ass_file(karaoke_lines, ass_path):
    if contains_devanagari(karaoke_lines):
        ass_font_name = (
            "Nirmala UI" if os.name == "nt" else "Kohinoor Devanagari"
        )
    else:
        ass_font_name = "Arial"

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Karaoke,{ass_font_name},80,&H0000D7FF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,1,0,1,3,0,2,40,40,120,1
Style: Female,{ass_font_name},80,&H00B469FF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,1,0,1,3,0,2,40,40,120,1
Style: Male,{ass_font_name},80,&H00FF901E,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,1,0,1,3,0,2,40,40,120,1
Style: Together,{ass_font_name},80,&H0000D7FF,&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,1,0,1,3,0,2,40,40,120,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    dialogue_lines = []

    for karaoke_line in karaoke_lines:
        word_tags = []
        for word_index, word in enumerate(karaoke_line["words"]):
            if word_index + 1 < len(karaoke_line["words"]):
                word_duration = (
                    karaoke_line["words"][word_index + 1]["start"]
                    - word["start"]
                )
            else:
                word_duration = word["end"] - word["start"]
            centiseconds = max(1, round(word_duration * 100))
            word_tags.append(
                "{\\kf" + str(centiseconds) + "}" + escape_ass_text(word["text"])
            )

        event_start = format_ass_time(karaoke_line["start"])
        event_end = format_ass_time(karaoke_line["end"] + 0.25)
        dialogue_text = " ".join(word_tags)
        voice_role = karaoke_line.get("voice_role", "solo")
        ass_style = {
            "female": "Female",
            "male": "Male",
            "together": "Together",
            "together_or_uncertain": "Together",
        }.get(voice_role, "Karaoke")
        dialogue_lines.append(
            f"Dialogue: 0,{event_start},{event_end},{ass_style},,0,0,0,,"
            f"{dialogue_text}"
        )

    ass_path.write_text(header + "\n".join(dialogue_lines) + "\n", encoding="utf-8")


def get_font_candidates(
    use_devanagari,
    operating_system_name=None,
    windows_directory=None,
):
    selected_operating_system = operating_system_name or os.name
    possible_paths = []

    if selected_operating_system == "nt":
        selected_windows_directory = Path(
            windows_directory
            or os.environ.get("WINDIR", "C:/Windows")
        )
        font_directory = selected_windows_directory / "Fonts"
        if use_devanagari:
            possible_paths.extend(
                [
                    font_directory / "NirmalaB.ttf",
                    font_directory / "Nirmala.ttf",
                    font_directory / "mangal.ttf",
                ]
            )
        possible_paths.extend(
            [
                font_directory / "arialbd.ttf",
                font_directory / "arial.ttf",
                font_directory / "calibrib.ttf",
                font_directory / "calibri.ttf",
            ]
        )
        return possible_paths

    if use_devanagari:
        possible_paths.extend(
            [
                Path("/System/Library/Fonts/Kohinoor.ttc"),
                Path("/usr/share/fonts/truetype/noto/"
                     "NotoSansDevanagari-Bold.ttf"),
                Path("/usr/share/fonts/truetype/noto/"
                     "NotoSansDevanagari-Regular.ttf"),
            ]
        )
    possible_paths.extend(
        [
            Path("/System/Library/Fonts/Supplemental/Arial Black.ttf"),
            Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf"),
            Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
            Path("/Library/Fonts/Arial.ttf"),
            Path("/System/Library/Fonts/Helvetica.ttc"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        ]
    )
    return possible_paths


def find_font_path(karaoke_lines):
    possible_paths = get_font_candidates(
        contains_devanagari(karaoke_lines)
    )
    for possible_path in possible_paths:
        if possible_path.exists():
            return possible_path
    raise FileNotFoundError(
        "No supported bold font was found for karaoke rendering."
    )


def find_title_font_path():
    for possible_path in get_font_candidates(use_devanagari=False):
        if possible_path.exists():
            return possible_path
    raise FileNotFoundError("No supported title font was found.")


def create_background():
    return Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), (0, 0, 0))


def choose_font(font_path, words, maximum_width, initial_size):
    font_size = initial_size
    while font_size >= KARAOKE_MINIMUM_FONT_SIZE:
        font = ImageFont.truetype(str(font_path), font_size)
        measurement_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        total_width = 0
        for word_index, word in enumerate(words):
            total_width += measurement_draw.textlength(word["text"], font=font)
            if word_index + 1 < len(words):
                total_width += measurement_draw.textlength(" ", font=font)
        if total_width <= maximum_width:
            return font
        font_size -= 2
    return ImageFont.truetype(str(font_path), KARAOKE_MINIMUM_FONT_SIZE)


def calculate_highlight_ratio(timed_word, current_time):
    word_start = float(timed_word["start"])
    word_end = float(timed_word["end"])

    if current_time <= word_start:
        return 0.0
    if current_time >= word_end:
        return 1.0

    word_duration = word_end - word_start
    if word_duration <= 0:
        raise ValueError("A karaoke word must have a positive duration.")

    highlight_ratio = (current_time - word_start) / word_duration
    return max(0.0, min(1.0, highlight_ratio))


def draw_karaoke_line(
    image,
    timed_words,
    current_time,
    vertical_position,
    font_path,
    highlight_color=TOGETHER_HIGHLIGHT_COLOR,
):
    if not timed_words:
        return

    font = choose_font(
        font_path,
        timed_words,
        VIDEO_WIDTH - 100,
        KARAOKE_INITIAL_FONT_SIZE,
    )
    image_draw = ImageDraw.Draw(image)
    word_widths = [
        image_draw.textlength(word["text"], font=font) for word in timed_words
    ]
    space_width = image_draw.textlength(" ", font=font)
    total_width = sum(word_widths) + space_width * (len(timed_words) - 1)
    horizontal_position = (VIDEO_WIDTH - total_width) / 2

    for word_index, word in enumerate(timed_words):
        word_position = (round(horizontal_position), vertical_position)
        image_draw.text(
            word_position,
            word["text"],
            font=font,
            fill=(255, 255, 255),
            stroke_width=2,
            stroke_fill=(0, 0, 0),
        )

        highlight_ratio = calculate_highlight_ratio(word, current_time)

        if highlight_ratio > 0:
            highlight_layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
            highlight_draw = ImageDraw.Draw(highlight_layer)
            highlight_draw.text(
                word_position,
                word["text"],
                font=font,
                fill=(*highlight_color, 255),
                stroke_width=2,
                stroke_fill=(0, 0, 0, 255),
            )
            crop_width = round(horizontal_position + word_widths[word_index] * highlight_ratio + 6)
            crop_box = (
                max(0, round(horizontal_position) - 6),
                max(0, vertical_position - 8),
                min(VIDEO_WIDTH, crop_width),
                min(VIDEO_HEIGHT, vertical_position + font.size + 18),
            )
            if crop_box[2] > crop_box[0]:
                cropped_highlight = highlight_layer.crop(crop_box)
                image.paste(cropped_highlight, crop_box[:2], cropped_highlight)

        horizontal_position += word_widths[word_index] + space_width


def build_display_pages(karaoke_lines):
    display_pages = []
    current_page = []
    current_group = None

    for line_index, karaoke_line in enumerate(karaoke_lines):
        display_group = karaoke_line.get("display_group")
        if display_group is None:
            display_group = (
                f"automatic-page-"
                f"{line_index // AUTOMATIC_LINES_PER_PAGE}"
            )

        if current_page and display_group != current_group:
            display_pages.append(current_page)
            current_page = []

        current_group = display_group
        current_page.append(karaoke_line)

    if current_page:
        display_pages.append(current_page)

    return display_pages


def find_display_page(karaoke_lines, current_time):
    if not karaoke_lines:
        return []

    display_pages = build_display_pages(karaoke_lines)

    for display_page in display_pages:
        page_start = display_page[0]["start"]
        page_end = max(line["end"] for line in display_page)

        if current_time < page_start:
            return display_page

        if current_time < page_end:
            return display_page

    return display_pages[-1]


def find_display_lines(karaoke_lines, current_time):
    display_page = find_display_page(karaoke_lines, current_time)
    if not display_page:
        return None, None

    top_line = display_page[0]
    bottom_line = display_page[1] if len(display_page) > 1 else None
    return top_line, bottom_line


def should_display_artist(artist):
    normalized_artist = artist.strip().casefold()
    return bool(normalized_artist) and "unknown" not in normalized_artist


def render_video(karaoke_lines, instrumental_path, output_path, title, artist, duration):
    font_path = find_font_path(karaoke_lines)
    background = create_background()
    title_font_path = find_title_font_path()
    title_font = ImageFont.truetype(str(title_font_path), 58)
    artist_font = ImageFont.truetype(str(title_font_path), 34)
    total_frames = math.ceil(duration * VIDEO_FRAMES_PER_SECOND)

    encoder_information = subprocess.run(
        ["ffmpeg", "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    if "h264_videotoolbox" in encoder_information:
        video_encoding_arguments = [
            "-c:v",
            "h264_videotoolbox",
            "-b:v",
            "6M",
        ]
    else:
        video_encoding_arguments = [
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "20",
        ]

    ffmpeg_command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{VIDEO_WIDTH}x{VIDEO_HEIGHT}",
        "-framerate",
        str(VIDEO_FRAMES_PER_SECOND),
        "-i",
        "-",
        "-i",
        str(instrumental_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        *video_encoding_arguments,
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "320k",
        "-shortest",
        str(output_path),
    ]

    ffmpeg_process = subprocess.Popen(
        ffmpeg_command,
        stdin=subprocess.PIPE,
    )

    frame_numbers = range(total_frames)
    if tqdm is not None:
        frame_numbers = tqdm(frame_numbers, desc="Rendering karaoke", unit="frame")

    try:
        for frame_number in frame_numbers:
            current_time = frame_number / VIDEO_FRAMES_PER_SECOND
            frame = background.copy()
            frame_draw = ImageDraw.Draw(frame)

            current_page = find_display_page(
                karaoke_lines,
                current_time,
            )

            if not current_page:
                title_width = frame_draw.textlength(title, font=title_font)
                frame_draw.text(
                    ((VIDEO_WIDTH - title_width) / 2, 285),
                    title,
                    font=title_font,
                    fill=(255, 215, 0),
                )
                if should_display_artist(artist):
                    artist_width = frame_draw.textlength(artist, font=artist_font)
                    frame_draw.text(
                        ((VIDEO_WIDTH - artist_width) / 2, 365),
                        artist,
                        font=artist_font,
                        fill=(255, 255, 255),
                    )

            if len(current_page) == 1:
                vertical_positions = [345]
            elif len(current_page) == 2:
                vertical_positions = [260, 430]
            else:
                vertical_positions = [185, 345, 505]

            for karaoke_line, vertical_position in zip(
                current_page,
                vertical_positions,
            ):
                draw_karaoke_line(
                    frame,
                    karaoke_line["words"],
                    current_time,
                    vertical_position,
                    font_path,
                    karaoke_line.get(
                        "highlight_color",
                        TOGETHER_HIGHLIGHT_COLOR,
                    ),
                )

            ffmpeg_process.stdin.write(frame.tobytes())
    finally:
        if ffmpeg_process.stdin is not None:
            ffmpeg_process.stdin.close()

    return_code = ffmpeg_process.wait()
    if return_code != 0:
        raise RuntimeError("FFmpeg could not render the karaoke MP4.")


def main():
    arguments = parse_arguments()
    instrumental_path = Path(arguments.instrumental).expanduser().resolve()
    vocals_path = None
    if arguments.vocals:
        vocals_path = Path(arguments.vocals).expanduser().resolve()
    timed_lyrics_path = None
    if arguments.timed_lyrics_file:
        timed_lyrics_path = Path(arguments.timed_lyrics_file).expanduser().resolve()

    if not instrumental_path.exists():
        raise FileNotFoundError(instrumental_path)
    if vocals_path is not None and not vocals_path.exists():
        raise FileNotFoundError(vocals_path)
    if timed_lyrics_path is not None and not timed_lyrics_path.exists():
        raise FileNotFoundError(timed_lyrics_path)
    if timed_lyrics_path is None and vocals_path is None:
        raise ValueError("Provide --vocals or --timed-lyrics-file.")

    prototype_directory = Path(__file__).resolve().parent
    work_directory = prototype_directory / "work"
    work_directory.mkdir(parents=True, exist_ok=True)

    if arguments.output:
        output_path = Path(arguments.output).expanduser().resolve()
    else:
        output_path = work_directory / f"{arguments.title} – Karaoke Prototype.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    duration = get_audio_duration(instrumental_path)
    print(f"Audio duration: {duration:.2f} seconds")

    lrclib_record = None
    match_details = None
    whisper_words = []
    timing_strategy = ""

    if timed_lyrics_path is not None:
        karaoke_lines = load_timed_lyrics(timed_lyrics_path)
        lyric_source = "user_lyrics_timed_from_official_lyric_video"
        lyric_text_status = "user_supplied_lyrics"
        alignment_confidence = 0.9
        timing_strategy = "user_supplied_line_timing"
        print("Using user-supplied lyrics with official lyric-video timing.")
    else:
        lrclib_record, match_details = search_lrclib(
            arguments.title,
            arguments.artist,
            duration,
        )

        if lrclib_record is None:
            print("No safe LRCLIB title + artist + duration match was accepted.")
        else:
            print(
                "Accepted LRCLIB match:",
                lrclib_record.get("trackName"),
                "by",
                lrclib_record.get("artistName"),
            )

        if arguments.require_synced_lyrics and (
            lrclib_record is None
            or not record_has_synchronized_lyrics(lrclib_record)
        ):
            raise RuntimeError(
                "No reliable synchronized LRCLIB lyrics were found. "
                "The karaoke video was stopped instead of publishing "
                "an incomplete Whisper draft."
            )

        if lrclib_record and lrclib_record.get("lyricsfile"):
            lyricsfile_text = lrclib_record["lyricsfile"]
            synced_lyric_lines = parse_lyricsfile(lyricsfile_text)

            if lyric_lines_have_word_timing(synced_lyric_lines):
                karaoke_lines, alignment_confidence = (
                    align_synced_lyrics(
                        synced_lyric_lines,
                        [],
                        duration,
                    )
                )
                lyric_source = "lrclib_lyricsfile_word_timing"
                timing_strategy = "lrclib_exact_word_timing"
            else:
                karaoke_lines = force_align_lyric_lines(
                    synced_lyric_lines,
                    vocals_path,
                    work_directory,
                    arguments.whisper_model,
                    duration,
                    lyricsfile_text,
                )
                alignment_confidence = calculate_alignment_confidence(
                    karaoke_lines
                )
                lyric_source = "lrclib_lyricsfile_forced_word_timing"
                timing_strategy = "stable_ts_forced_alignment"
            lyric_text_status = "matched_lrclib_lyrics"

        elif lrclib_record and lrclib_record.get("syncedLyrics"):
            synced_lyric_lines = parse_synced_lyrics(
                lrclib_record["syncedLyrics"]
            )
            karaoke_lines = force_align_lyric_lines(
                synced_lyric_lines,
                vocals_path,
                work_directory,
                arguments.whisper_model,
                duration,
            )
            alignment_confidence = calculate_alignment_confidence(
                karaoke_lines
            )
            lyric_source = "lrclib_synced_forced_word_timing"
            lyric_text_status = "matched_lrclib_lyrics"
            timing_strategy = "stable_ts_forced_alignment"

        else:
            whisper_json_path = run_whisper(
                vocals_path,
                work_directory,
                arguments.whisper_model,
            )
            whisper_words, whisper_lines = load_whisper_data(
                whisper_json_path
            )

            lyric_source = "whisper_draft"
            lyric_text_status = "unverified_whisper_draft"
            alignment_confidence = 1.0
            karaoke_lines = whisper_lines
            timing_strategy = "raw_whisper_word_timing"

    if (
        lrclib_record
        and lyric_source == "whisper_draft"
        and lrclib_record.get("plainLyrics")
    ):
        aligned_lines, alignment_confidence = align_plain_lyrics(
            lrclib_record["plainLyrics"],
            whisper_words,
        )
        if aligned_lines and alignment_confidence >= 0.35:
            karaoke_lines = aligned_lines
            lyric_source = "lrclib_plain_with_whisper_word_timing"
            lyric_text_status = "matched_lrclib_lyrics"
            timing_strategy = "plain_lyrics_matched_to_whisper"

    validate_word_timed_lines(karaoke_lines)

    voice_analysis = analyze_duet_singing_voices(
        karaoke_lines,
        vocals_path,
        work_directory,
    )
    duet_was_detected = apply_duet_voice_analysis(
        karaoke_lines,
        voice_analysis,
    )
    if duet_was_detected:
        print(
            "Confident male/female duet detected: female sections are "
            "pink, male sections are blue, and shared or uncertain "
            "sections are yellow."
        )
    else:
        print("No confident duet detected: using normal yellow highlighting.")

    lyrics_were_romanized = romanize_karaoke_lines(karaoke_lines)
    if lyrics_were_romanized:
        lyric_text_status += "_romanized_to_latin"

    ass_path = output_path.with_suffix(".ass")
    write_ass_file(karaoke_lines, ass_path)

    report = {
        "title": arguments.title,
        "artist": arguments.artist,
        "duration": duration,
        "lyric_source": lyric_source,
        "lyric_text_status": lyric_text_status,
        "timing_strategy": timing_strategy,
        "timing_alignment_confidence": round(alignment_confidence, 4),
        "duet_analysis": voice_analysis,
        "lrclib_match": None,
        "lrclib_match_details": match_details,
        "karaoke_line_count": len(karaoke_lines),
        "ass_path": str(ass_path),
        "video_path": str(output_path),
    }
    if lrclib_record:
        report["lrclib_match"] = {
            "id": lrclib_record.get("id"),
            "track_name": lrclib_record.get("trackName"),
            "artist_name": lrclib_record.get("artistName"),
            "album_name": lrclib_record.get("albumName"),
            "duration": lrclib_record.get("duration"),
            "has_lyricsfile": bool(lrclib_record.get("lyricsfile")),
            "has_synced_lyrics": bool(lrclib_record.get("syncedLyrics")),
        }

    report_path = output_path.with_suffix(".report.json")
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("Lyric source:", lyric_source)
    print("Lyric text status:", lyric_text_status)
    print("Timing strategy:", timing_strategy)
    print(f"Timing alignment confidence: {alignment_confidence:.1%}")
    print("ASS file:", ass_path)
    print("Rendering MP4:", output_path)
    render_video(
        karaoke_lines,
        instrumental_path,
        output_path,
        arguments.title,
        arguments.artist,
        duration,
    )
    print("Completed:", output_path)


if __name__ == "__main__":
    main()
