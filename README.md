# Local karaoke video pipeline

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

## Windows 11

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

## Existing macOS commands

The existing commands remain unchanged:

```bash
kareoke "/absolute/path/to/song.mp3"
kareoke-video "https://www.youtube.com/watch?v=VIDEO_ID"
```
