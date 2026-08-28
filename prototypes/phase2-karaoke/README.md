# Phase 2 karaoke prototype

Question being tested:

> Can a local workflow find the correct LRCLIB lyrics using title, artist, and
> duration, force-align those exact lyrics to the vocal audio, and render one
> consistently highlighted karaoke MP4 with the existing instrumental?

Run:

```bash
python3 prototype_karaoke.py \
  --instrumental "/absolute/path/to/instrumental.mp3" \
  --vocals "/absolute/path/to/vocals.wav" \
  --title "Song title" \
  --artist "Artist name"
```

The prototype deliberately keeps its generated files inside `work/`. Whisper
JSON is reused on later runs so visual rerenders do not repeat transcription.

Permanent lyric and display rules tested by this prototype:

- Match LRCLIB using the cleaned song title, artist, and duration.
- Use exact Lyricsfile word timing when LRCLIB supplies it. Otherwise, use its
  synchronized line windows and locally force-align every correct lyric word
  to the vocal audio with stable-ts.
- Reject zero-length, overlapping, out-of-order, or implausibly long word
  timings before rendering the video.
- Stop instead of publishing an incomplete Whisper-only lyric draft when no
  reliable synchronized LRCLIB lyrics are available.
- Convert Devanagari Hindi lyrics into readable Roman Hindi locally.
- Show three consecutive lyric lines on a black background. Upcoming words
  remain white, and completed/current words fill yellow from left to right.
- Keep the next lyric page visible during introductions and instrumental gaps.
  The screen never becomes blank.
- Wrap long lines without dropping or reordering any lyric words.
- Analyse singing-voice sections locally. A normal or uncertain song remains
  yellow. Only a confidently detected male/female duet enables pink female,
  blue male, and yellow shared-section highlighting.

The Hindi conversion uses the local `epitran` phonetic transliterator, with
`indic-transliteration` as a fallback. Install the prototype dependencies once
with:

```bash
python3 -m pip install -r requirements.txt
```

The forced-alignment environment is separate from the main environment:

```bash
uv venv --python 3.12 ../../.timing-venv
uv pip install --python ../../.timing-venv/bin/python \
  -r timing-requirements.txt
```

On Windows, use the repository-level `setup-windows.ps1` installer instead of
the Unix commands above. It creates the equivalent environment under
`.timing-venv\Scripts\python.exe`. See the root `WINDOWS.md` guide.

Duet analysis uses a separate local Essentia environment:

```bash
uv venv --python 3.12 ../../.voice-venv
uv pip install --python ../../.voice-venv/bin/python \
  -r voice-requirements.txt
```

Essentia does not currently supply a native Windows Python wheel. On Windows,
this optional duet-color stage safely stays disabled and the normal yellow
karaoke highlighting is used. Instrumental creation, lyrics, word timing and
MP4 rendering still run locally.

The cached Essentia `gender-discogs-effnet-1` classifier reports 85.6% normalized
five-fold cross-validation accuracy. Its output is treated conservatively: the
song must contain repeated, confident evidence for both voice classes before
duet colors are enabled. Ambiguous duet sections stay yellow instead of being
forced into pink or blue.

## Finished terminal command

The installed command runs the complete process without ChatGPT intervention:

```bash
kareoke-video "https://www.youtube.com/watch?v=VIDEO_ID"
```

It downloads the song temporarily, creates the cleaned instrumental and vocal
timing stem, finds synchronized lyrics, converts Hindi lyrics to Latin text,
force-aligns the exact lyric words to the vocal timing, and saves one non-overwriting
`<song title> – Karaoke.mp4` in `~/Downloads`. Temporary audio and subtitle
files are removed after the MP4 succeeds. If synchronized lyrics cannot be
matched safely, the command stops and explains the problem instead of creating
a misleading video.
