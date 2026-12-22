"""Sequential local V2 listening benchmark. Run with --watch for live progress."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

from audio_export import export
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "outputs" / "v2-review"
STATUS = WORK / "status.json"
# Years refer to the recordings, not the upload dates. Keep the final three blind.
SONGS = [
    ("dhool", "Dhool Mathe Lagai", None),
    ("tum", "Tum Jo Mil Gaye Ho", "esyWWkehnXs"),
    ("1964", "Lag Ja Gale", "TFr6G5zveS8"),
    ("1972", "O Mere Dil Ke Chain", "5eyflIV8pzM"),
    ("1980", "Aap Jaisa Koi", "1jf5kuvScJc"),
    ("1992", "Pehla Nasha", "iSUK1QoK9-E"),
    ("2003", "Kal Ho Naa Ho", "oq5Ocx_rEv8"),
    ("2013", "Kabira Encore", "lwLVJ0E8gN4"),
    ("2022", "Kesariya", "g6fnFALEseI"),
    ("1968", "Aaj Kal Tere Mere Pyar Ke Charche", "eGfCyG9qgC0"),
    ("1998", "Chaiyya Chaiyya", "lZLxjLYyhYQ"),
    ("2009", "Iktara", "akjdj6iHttY"),
]
STAGES = [
    "Prepare source",
    "Primary RoFormer",
    "Secondary RoFormer",
    "Compare mixes",
    "Verify export",
]


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    temporary.replace(path)


def update(state, index, stage, detail="", finished=False):
    if detail:
        state["separated"] = index * 3 + stage
        progress = state["separated"]
    else:
        progress = (
            index * 5
            + stage
            + max(0, state.get("separated", 0) - index * 3 - min(stage, 3))
        )
    state.update(
        index=index,
        stage=stage,
        detail=detail,
        finished=finished,
        progress=progress,
        changed=time.time(),
        pid=os.getpid(),
    )
    save(STATUS, state)


def running(state):
    import psutil

    try:
        worker = psutil.Process(state["pid"])
        return (
            worker.is_running()
            and worker.status() != psutil.STATUS_ZOMBIE
            and worker.create_time() <= state["started"] + 1
        )
    except psutil.NoSuchProcess:
        return False


def watch():
    if not STATUS.exists():
        sys.exit("No benchmark status yet.")
    with tqdm(
        total=len(SONGS) * len(STAGES),
        unit="stage",
        dynamic_ncols=True,
        bar_format="{desc} {percentage:5.1f}%|{bar}| {n_fmt}/{total_fmt} {postfix}",
    ) as bar:
        previous = None
        while True:
            state = json.loads(STATUS.read_text(encoding="utf-8"))
            index, stage = state["index"], state["stage"]
            bar.n = state["progress"]
            if state["finished"]:
                bar.set_description_str("Queue finished")
                bar.set_postfix_str(
                    f"{state['passed']} verified, {len(state['failed'])} failed"
                )
                if state["failed"]:
                    tqdm.write(str(state["failed"]))
                break
            if index != previous:
                tqdm.write(
                    f"Song {index + 1}/{len(SONGS)} | {SONGS[index][1]} | {state['passed']} verified | {len(state['failed'])} failed"
                )
                previous = index
            elapsed = int(time.time() - state["changed"])
            bar.set_description_str(STAGES[stage])
            bar.set_postfix_str(
                f"{state['detail']} {elapsed // 60}m {elapsed % 60:02d}s"
            )
            if not running(state):
                tqdm.write("Worker stopped. See worker.log and run again to resume.")
                break
            time.sleep(1)


def prepare(folder, identifier, local):
    import kareoke

    source = folder / "input" / "song.wav"
    if source.exists():
        return source
    if identifier:
        sources = [
            path
            for path in folder.glob("source.*")
            if path.suffix in (".webm", ".m4a", ".mp4", ".opus")
        ]
        if sources:
            local = sources[0]
        else:
            local, _ = kareoke.download_youtube_audio(
                "https://youtu.be/" + identifier, folder, convert_to_mp3=False
            )
    if not local:
        raise ValueError("Supply --dhool with the local Dhool source on the first run.")
    temporary = folder / "decoded.wav"
    kareoke.prepare_input(local.resolve(), temporary)
    temporary.replace(source)
    return source


def separate(folder, source, model, name):
    import kareoke
    import soundfile

    destination = folder / name
    destination.mkdir(exist_ok=True)

    def validate():
        for stem in ("instrumental", "vocal"):
            info = soundfile.info(kareoke.find_stem_file(destination, stem))
            if (
                info.frames != soundfile.info(source).frames
                or info.samplerate != 44100
                or info.channels != 2
            ):
                raise ValueError("Incomplete stem")

    try:
        validate()
    except (FileNotFoundError, ValueError, soundfile.LibsndfileError):
        for attempt in range(2):
            try:
                kareoke.run_separator(model, source.parent, destination)
                validate()
                break
            except (
                subprocess.CalledProcessError,
                FileNotFoundError,
                ValueError,
                soundfile.LibsndfileError,
            ):
                if attempt:
                    raise
                traceback.print_exc()
                print("Retrying", model, "in 15 seconds", flush=True)
                time.sleep(15)
    return kareoke.find_stem_file(destination, "instrumental")


def run(arguments):
    import kareoke
    import psutil
    from arrangement import reconstruct

    state = {"passed": 0, "failed": {}, "started": time.time()}
    if STATUS.exists():
        old = json.loads(STATUS.read_text(encoding="utf-8"))
        if not old["finished"] and running(old):
            raise RuntimeError("A queue is already running")
    if arguments.wait_for:
        process = (
            psutil.Process(arguments.wait_for)
            if psutil.pid_exists(arguments.wait_for)
            else None
        )
        last = None
        while (
            process
            and process.is_running()
            and process.status() != psutil.STATUS_ZOMBIE
        ):
            current = (
                (0, 2)
                if not (WORK / "tum.log").exists()
                else (1, 2 if b"becruily" in (WORK / "tum.log").read_bytes() else 1)
            )
            if current != last:
                update(state, *current, "existing separation")
                last = current
            time.sleep(3)
    state.pop("separated", None)
    for index, (key, title, identifier) in enumerate(SONGS):
        started = time.time()
        folder = WORK / key
        output = folder / (title + " - V2 Instrumental.mp3")
        report = folder / "report.json"
        print(time.ctime(), title, flush=True)
        try:
            if output.exists() and report.exists() and not arguments.remix:
                state["passed"] += 1
                continue
            update(state, index, 0)
            if shutil.disk_usage(WORK).free < 3 * 1024**3:
                raise OSError("Less than 3 GiB available")
            (folder / "input").mkdir(exist_ok=True, parents=True)
            source = prepare(folder, identifier, arguments.dhool)
            update(state, index, 1)
            primary = separate(folder, source, kareoke.primary_model_name, "primary")
            update(state, index, 2)
            secondary = separate(
                folder, source, kareoke.secondary_model_name, "secondary"
            )
            vocals = kareoke.find_stem_file(folder / "primary", "vocal")
            update(state, index, 3)
            master = folder / "master.wav"
            sections = reconstruct(source, primary, secondary, vocals, master)
            update(state, index, 4)
            peak = export(master, output, replace=True)
            save(
                report,
                {
                    "title": title,
                    "video": identifier,
                    "group": "reference"
                    if index < 2
                    else "holdout"
                    if index >= 9
                    else "development",
                    "seconds": time.time() - started,
                    "peak": peak,
                    "sections": sections,
                },
            )
            master.unlink()
            state["passed"] += 1
        except Exception as error:  # noqa: BLE001 - Log each failure and continue the queue.
            state["failed"][title] = str(error)
            traceback.print_exc()
    update(state, len(SONGS), 0, finished=True)
    return int(bool(state["failed"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--wait-for", type=int)
    parser.add_argument("--dhool", type=Path)
    parser.add_argument(
        "--remix",
        action="store_true",
        help="Rebuild benchmark mixes using completed stems",
    )
    arguments = parser.parse_args()
    WORK.mkdir(exist_ok=True, parents=True)
    if arguments.watch:
        try:
            watch()
        except KeyboardInterrupt:
            pass
    else:
        sys.exit(run(arguments))
