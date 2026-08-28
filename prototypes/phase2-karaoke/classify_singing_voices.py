#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import numpy as np
from essentia.standard import (
    MonoLoader,
    TensorflowPredict2D,
    TensorflowPredictEffnetDiscogs,
)


WORKSPACE_PATH = Path(__file__).resolve().parents[2]
MODEL_DIRECTORY = WORKSPACE_PATH / ".model-cache" / "voice-gender"
EMBEDDING_MODEL_PATH = MODEL_DIRECTORY / "discogs-effnet-bs64-1.pb"
GENDER_MODEL_PATH = MODEL_DIRECTORY / "gender-discogs-effnet-1.pb"
CONFIDENT_PROBABILITY = 0.72
MINIMUM_CLASS_DURATION = 4.0
MINIMUM_CLASS_LINE_COUNT = 2


def parse_arguments():
    argument_parser = argparse.ArgumentParser(
        description="Detect a confident male/female singing duet locally."
    )
    argument_parser.add_argument("--audio", required=True)
    argument_parser.add_argument("--lines", required=True)
    argument_parser.add_argument("--output", required=True)
    return argument_parser.parse_args()


def select_prediction_indexes(
    prediction_times,
    line_start,
    line_end,
):
    matching_indexes = np.flatnonzero(
        (prediction_times >= line_start)
        & (prediction_times <= line_end)
    )
    if len(matching_indexes) > 0:
        return matching_indexes

    line_middle = (line_start + line_end) / 2.0
    nearest_index = int(np.argmin(np.abs(prediction_times - line_middle)))
    return np.array([nearest_index])


def summarize_line_predictions(
    line_window,
    predictions,
    prediction_times,
):
    prediction_indexes = select_prediction_indexes(
        prediction_times,
        float(line_window["start"]),
        float(line_window["end"]),
    )
    line_predictions = predictions[prediction_indexes]
    female_probability = float(np.mean(line_predictions[:, 0]))
    male_probability = float(np.mean(line_predictions[:, 1]))
    female_frame_share = float(
        np.mean(line_predictions[:, 0] >= CONFIDENT_PROBABILITY)
    )
    male_frame_share = float(
        np.mean(line_predictions[:, 1] >= CONFIDENT_PROBABILITY)
    )

    if female_probability >= CONFIDENT_PROBABILITY:
        initial_role = "female"
    elif male_probability >= CONFIDENT_PROBABILITY:
        initial_role = "male"
    else:
        initial_role = "uncertain"

    return {
        "line_index": int(line_window["line_index"]),
        "start": float(line_window["start"]),
        "end": float(line_window["end"]),
        "female_probability": round(female_probability, 4),
        "male_probability": round(male_probability, 4),
        "female_frame_share": round(female_frame_share, 4),
        "male_frame_share": round(male_frame_share, 4),
        "initial_role": initial_role,
    }


def detect_confident_duet(line_results):
    female_lines = [
        line_result
        for line_result in line_results
        if line_result["initial_role"] == "female"
    ]
    male_lines = [
        line_result
        for line_result in line_results
        if line_result["initial_role"] == "male"
    ]
    female_duration = sum(
        line_result["end"] - line_result["start"]
        for line_result in female_lines
    )
    male_duration = sum(
        line_result["end"] - line_result["start"]
        for line_result in male_lines
    )

    is_duet = (
        len(female_lines) >= MINIMUM_CLASS_LINE_COUNT
        and len(male_lines) >= MINIMUM_CLASS_LINE_COUNT
        and female_duration >= MINIMUM_CLASS_DURATION
        and male_duration >= MINIMUM_CLASS_DURATION
    )
    return is_duet, female_duration, male_duration


def assign_duet_roles(line_results, is_duet):
    for line_result in line_results:
        if not is_duet:
            line_result["voice_role"] = "solo"
            continue

        female_share = line_result["female_frame_share"]
        male_share = line_result["male_frame_share"]
        both_classes_appear = female_share >= 0.2 and male_share >= 0.2

        if both_classes_appear:
            line_result["voice_role"] = "together"
        elif line_result["initial_role"] == "female":
            line_result["voice_role"] = "female"
        elif line_result["initial_role"] == "male":
            line_result["voice_role"] = "male"
        else:
            line_result["voice_role"] = "together_or_uncertain"


def main():
    arguments = parse_arguments()
    audio_path = Path(arguments.audio).expanduser().resolve()
    line_path = Path(arguments.lines).expanduser().resolve()
    output_path = Path(arguments.output).expanduser().resolve()

    for required_path in [
        audio_path,
        line_path,
        EMBEDDING_MODEL_PATH,
        GENDER_MODEL_PATH,
    ]:
        if not required_path.exists():
            raise FileNotFoundError(required_path)

    line_windows = json.loads(line_path.read_text(encoding="utf-8"))
    audio = MonoLoader(filename=str(audio_path), sampleRate=16000)()
    embedding_model = TensorflowPredictEffnetDiscogs(
        graphFilename=str(EMBEDDING_MODEL_PATH),
        output="PartitionedCall:1",
    )
    embeddings = embedding_model(audio)
    gender_model = TensorflowPredict2D(
        graphFilename=str(GENDER_MODEL_PATH),
        output="model/Softmax",
    )
    predictions = np.asarray(gender_model(embeddings))
    if predictions.ndim != 2 or predictions.shape[1] != 2:
        raise RuntimeError("The singing-voice model returned invalid data.")

    audio_duration = len(audio) / 16000.0
    prediction_step = audio_duration / max(1, len(predictions))
    prediction_times = (
        np.arange(len(predictions), dtype=np.float64) + 0.5
    ) * prediction_step

    line_results = [
        summarize_line_predictions(
            line_window,
            predictions,
            prediction_times,
        )
        for line_window in line_windows
    ]
    is_duet, female_duration, male_duration = detect_confident_duet(
        line_results
    )
    assign_duet_roles(line_results, is_duet)

    output_data = {
        "is_duet": is_duet,
        "status": "confident_male_female_duet"
        if is_duet
        else "solo_or_unconfirmed",
        "model": "gender-discogs-effnet-1",
        "published_cross_validation_accuracy": 0.856,
        "female_confident_duration": round(female_duration, 3),
        "male_confident_duration": round(male_duration, 3),
        "line_results": line_results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output_data, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
