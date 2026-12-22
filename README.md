# Kareoke Maker

Create a stereo 320 kbps instrumental from one YouTube song or a local audio
file. Audio processing runs on your computer. Internet access is needed to
fetch a link and to download the model weights the first time.

## Audio only

After setup, run one of these commands. Replace the example link or path
with a recording you have permission to use.

```bash
kareoke "https://www.youtube.com/watch?v=VIDEO_ID"
kareoke "/path/to/song.mp3" --mode rich
```

Links use **rich** mode and save to Downloads. Local files keep the original
**clean** mode and save beside the input. Use `--output-directory "folder"`
to choose another location. Existing files are preserved with numbered copies.

| Option | What you hear |
| --- | --- |
| `--mode clean` | Original separation and restoration, with no generated instruments |
| `--mode rich` | Adaptive tonal balance plus quiet synthesized accompaniment |
| `--mode rich --no-guide` | The richer backing without a flute-like melody cue |

### How V2 rich mode works

1. Decode to stereo 44.1 kHz floating-point WAV and run both Mel-Band
   RoFormer models one at a time.
2. Find musical sections and compare recurring passages. Use bass notes,
   attack timing and the estimated sung pitch to shape quiet backing parts.
3. Compare five options per section. These include the primary instrumental,
   restored backing and three amounts of synthesized accompaniment.
   Level-matched comparisons weight musical fit at 35%, midrange clarity at
   30%, dynamics at 20% and stereo width at 15%. A replacement needs to beat
   the original by more than five points. Sparse passages can stay sparse.
4. Crossfade overlapping sections. Encode one 320 kbps MP3 and decode it
   to check sample count, stereo format and true peak. If the peak exceeds
   −1 dBTP, lower the gain and encode again from the WAV.

This is an estimated arrangement. It can miss notes or choose a wrong harmony,
especially with overlapping singers, unusual tuning or fast changes. The
generated parts cannot recover the original studio stems. Choose clean mode
when you need only the instruments captured in the recording.

### Optional V2 benchmark

Run these commands in separate terminals from the repository root on Mac.
The first command processes twelve recordings sequentially. The second
displays progress. Supply your own local Dhool recording on the first run.

```bash
.venv/bin/python scripts/benchmark_v2.py --dhool "/path/to/Dhool.mp3"
.venv/bin/python scripts/benchmark_v2.py --watch
```

On Windows use `.venv\Scripts\python.exe` in place of `.venv/bin/python`.
Run the first command again to resume. Add `--remix` to rebuild the mixes
after changing settings. The benchmark keeps decoded sources, stems and
per-section reports under `outputs/v2-review/`. It reuses cached sources
even if the supplied path changes. Move the corresponding song folder
aside before testing a different recording. Verified exports still need
listening review.

## Apple Silicon audio setup

Use Python 3.12, Git, FFmpeg (including ffprobe) and a current Node.js LTS.
Run these commands in the cloned repository.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-macos.txt
alias kareoke="\"$PWD/.venv/bin/python\" \"$PWD/scripts/kareoke.py\""
kareoke --help
```

The alias lasts for this shell. You can also invoke
`.venv/bin/python scripts/kareoke.py` directly. Apple Silicon uses MLX.
No Whisper or lyric alignment setup is needed for audio.

## Windows 11 audio setup

With Python 3.12, Git, FFmpeg and Node.js LTS on PATH, open PowerShell in
the cloned project. The audio workflow uses PyTorch on the CPU, including
on Intel Iris Xe laptops.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-windows.txt
.\bin\kareoke.cmd "https://www.youtube.com/watch?v=VIDEO_ID"
```

If the full Windows setup is already installed, update the main environment
with the same pip command. The existing `kareoke` command works in a new shell.

## Optional karaoke video


This project turns one YouTube song link into one local karaoke MP4:

1. Download the song audio.
2. Create a cleaned instrumental and a vocal timing stem with two
   Mel-Band RoFormer models.
3. Find synchronized lyrics through LRCLIB.
4. Force-align the correct lyric words locally with stable-ts and Whisper.
5. Romanize Devanagari Hindi lyrics into readable Latin text.
6. Render large white lyrics on black, with a synchronized yellow fill.

The finished video is saved in the current user's `Downloads` folder. Model
weights are downloaded once and reused locally. No paid API is required.

### Windows 11 video setup

Requirements:

- 64-bit Windows 11
- 16 GB RAM or more
- Approximately 8 GB free disk space for environments, model weights and
  temporary files
- Internet access during setup and while downloading a YouTube song

Open PowerShell inside the cloned project and run:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup-windows.ps1
```

After setup, open a new terminal and run:

```powershell
kareoke-video "https://www.youtube.com/watch?v=VIDEO_ID"
```

The Intel Iris Xe GPU is not treated as a CUDA GPU. The two RoFormer models run
sequentially through PyTorch CPU, keeping memory use suitable for a 16 GB
laptop. Keep the laptop plugged in, prevent sleep, and leave the Windows page
file set to **System managed**.

For a three-to-five-minute song on a 13th-generation Core i7 U/P-series laptop,
plan for roughly **1 to 3 hours**, with some tracks or power-limited laptops
potentially taking longer. Separation is most of that time. Whisper alignment
and MP4 rendering are comparatively smaller stages. This is an engineering
estimate until the exact Windows laptop is benchmarked.

The core instrumental, lyric-alignment and MP4 pipeline works natively on
Windows. Optional automatic duet coloring currently falls back to the normal
yellow style because Essentia does not publish a native Windows Python wheel.
This fallback never blocks video creation.

See [WINDOWS.md](WINDOWS.md) for troubleshooting and verification details.
