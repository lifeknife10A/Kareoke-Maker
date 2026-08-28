# Windows installation and compatibility

## Target laptop

The native Windows path is designed for:

- Windows 11 Home, 64-bit
- 13th-generation Intel Core i7 U/P-series processor
- 16 GB LPDDR4x RAM
- Intel Iris Xe integrated graphics
- NVMe SSD

Iris Xe is not used as CUDA hardware. Separation runs on the CPU using the
official PyTorch backend supported by `melband-roformer-infer`. Both large
models run in separate processes and therefore are not held in RAM together.

## One-time setup

Clone the repository, open PowerShell inside it, and run:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\setup-windows.ps1
```

The setup script:

1. Installs Python 3.12, FFmpeg, Node.js LTS and Git through `winget` when
   missing.
2. Creates the main and timing Python environments.
3. Installs dependencies whose Windows x64 resolution has been checked.
4. Downloads the 871 MB primary RoFormer, 415 MB secondary RoFormer and
   Whisper small model into `.model-cache`.
5. Adds the project's `bin` directory to the current user's PATH.
6. Runs the compatibility checker and regression tests.

Model downloads can be skipped during a developer-only setup with:

```powershell
.\setup-windows.ps1 -SkipModelDownloads
```

The ordinary end-user setup should not use that option.

## Running it

Open a new PowerShell or Command Prompt after setup:

```powershell
kareoke-video "https://www.youtube.com/watch?v=VIDEO_ID"
```

For an existing local audio file:

```powershell
kareoke "C:\Users\YourName\Downloads\song.mp3"
```

## Storage, memory and runtime

- Keep at least 8 GB free before starting.
- Keep the Windows page file set to **System managed**.
- Close games, browsers with many tabs and other memory-heavy applications.
- Keep the laptop connected to power and set sleep to **Never** for the run.
- A three-to-five-minute song is expected to take approximately 1 to 3 hours
  on the target CPU, but thermally limited machines can take longer.

The pipeline prioritizes identical output logic and low memory risk over speed.
It does not attempt experimental DirectML acceleration on Iris Xe.

## Compatibility decisions by stage

| Stage | Windows implementation |
|---|---|
| YouTube download | `yt-dlp` with Node.js LTS |
| Audio conversion | FFmpeg and FFprobe from PATH |
| Primary separation | Kim Mel-Band RoFormer, PyTorch CPU |
| Secondary separation | Becruily Deux RoFormer, PyTorch CPU |
| Restoration and cleanup | NumPy, SciPy, librosa and SoundFile |
| Lyrics | LRCLIB over HTTPS |
| Word alignment | stable-ts plus Whisper small, PyTorch CPU |
| Hindi romanization | `indic-transliteration` fallback |
| Text fonts | Arial or Nirmala UI from Windows Fonts |
| MP4 rendering | Pillow plus FFmpeg `libx264` fallback |
| Duet colors | Safe yellow fallback on native Windows |

## Verification

Run the compatibility checker at any time:

```powershell
.\.venv\Scripts\python.exe scripts\platform_smoke_test.py
```

When the project is pushed to GitHub, `.github/workflows/windows.yml` installs
the dependencies and executes the unit tests on `windows-latest`. This catches
future path, package and import regressions without downloading the large model
weights during CI.
