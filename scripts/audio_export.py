"""Verify the encoded audio before publishing it beside the source."""

import os
import subprocess
import tempfile
from pathlib import Path


def export(master, output, *, replace=False):
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".kareoke-") as folder:
        temporary = Path(folder) / "checked.mp3"
        peak = encode(master, temporary)
        if replace:
            temporary.replace(output)
        else:
            # Exclusive creation also protects a concurrent run's result.
            os.link(temporary, output)
        return peak


def encode(master, temporary):
    import soundfile

    gain = 0.0
    for attempt in range(4):
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-i",
                str(master),
                "-af",
                f"alimiter=limit=0.82:attack=5:release=100:level=false:latency=true,volume={gain}dB",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "320k",
                str(temporary),
            ],
            check=True,
        )
        result = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-nostats",
                "-xerror",
                "-i",
                str(temporary),
                "-af",
                "ebur128=peak=true:framelog=verbose",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        peak = float(result.stderr.rsplit("Peak:", 1)[1].split()[0])
        if peak <= -1:
            break
        # Attenuate after the limiter so it cannot undo the correction.
        gain -= peak + 1.4
    else:
        raise ValueError("Decoded peak exceeded -1 dBTP")
    info = soundfile.info(temporary)
    if (
        info.channels != 2
        or info.samplerate != 44100
        or info.frames != soundfile.info(master).frames
    ):
        raise ValueError("Export duration or stereo check failed")
    return peak
