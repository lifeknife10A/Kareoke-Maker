#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import stable_whisper


WORKSPACE_PATH = Path(__file__).resolve().parents[2]
WHISPER_MODEL_DIRECTORY = WORKSPACE_PATH / ".model-cache" / "whisper"


def parse_arguments() -> argparse.Namespace:
    argument_parser = argparse.ArgumentParser(
        description="Force-align timed lyric lines to an audio file."
    )
    argument_parser.add_argument("--audio", required=True)
    argument_parser.add_argument("--segments", required=True)
    argument_parser.add_argument("--output", required=True)
    argument_parser.add_argument("--model", default="small")
    argument_parser.add_argument("--language", required=True)
    return argument_parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    audio_path = Path(arguments.audio).expanduser().resolve()
    segment_path = Path(arguments.segments).expanduser().resolve()
    output_path = Path(arguments.output).expanduser().resolve()

    with segment_path.open("r", encoding="utf-8") as input_file:
        input_segments = json.load(input_file)

    alignment_model = stable_whisper.load_model(
        arguments.model,
        download_root=str(WHISPER_MODEL_DIRECTORY),
    )
    alignment_result = alignment_model.align_words(
        str(audio_path),
        input_segments,
        language=arguments.language,
        regroup=False,
        verbose=False,
    )

    if len(alignment_result.segments) != len(input_segments):
        raise RuntimeError(
            "Forced alignment changed the number of lyric lines."
        )

    output_lines = []
    for input_segment, aligned_segment in zip(
        input_segments,
        alignment_result.segments,
        strict=True,
    ):
        output_words = []
        for aligned_word in aligned_segment.words:
            word_text = aligned_word.word.strip()
            if not word_text:
                continue
            output_words.append(
                {
                    "text": word_text,
                    "start": float(aligned_word.start),
                    "end": float(aligned_word.end),
                    "probability": float(aligned_word.probability),
                }
            )

        output_lines.append(
            {
                "text": input_segment["text"],
                "source_start": float(input_segment["start"]),
                "source_end": float(input_segment["end"]),
                "words": output_words,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output_lines, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
