"""Keep a compact map of the song. Audio stays in the temporary stem files."""

from dataclasses import dataclass
from itertools import pairwise

import numpy
import soundfile
from accompaniment import band_filter, bass_phrases, level_frames, percussion_times
from scipy import ndimage, signal


@dataclass
class Section:
    start: int
    end: int
    target: float
    beat_seconds: float
    related: list
    confidence: float


def read_audio(path, start, end):
    audio, _ = soundfile.read(
        path, start=start, stop=end, dtype="float32", always_2d=True
    )
    if audio.shape != (end - start, 2) or not numpy.isfinite(audio).all():
        raise ValueError(f"Missing or invalid stereo samples in {path.name}")
    return audio


def check_stems(source, primary, secondary, vocals, sample_rate):
    """Check actual decoded sample counts and timing before any model blend."""
    frames = soundfile.info(source).frames
    for path in (primary, secondary, vocals):
        info = soundfile.info(path)
        if (
            info.frames != frames
            or info.channels != 2
            or info.samplerate != sample_rate
        ):
            raise ValueError(f"Stem duration, channels or rate mismatch in {path.name}")
    for start in range(0, frames, 10 * sample_rate):
        end = min(start + 10 * sample_rate, frames)
        first = read_audio(primary, start, end)
        second = read_audio(secondary, start, end)
        reference = read_audio(source, start, end)
        voice = read_audio(vocals, start, end)
        if numpy.max(abs(reference - first - voice)) > 0.001:
            raise ValueError("Separated stems do not sum to the decoded source")
        # A voice-only passage can give an arbitrary correlation peak.
        for backing in (first, second):
            music = backing.mean(axis=1)
            original = reference.mean(axis=1)
            scale = numpy.linalg.norm(music) * numpy.linalg.norm(original)
            if scale < 1e-5:
                continue
            correlation = signal.correlate(original, music, method="fft")
            lag = int(correlation.argmax()) - len(music) + 1
            if correlation.max() > 0.45 * scale and abs(lag) > 2:
                raise ValueError(f"Stem timing differs by {lag} samples")
    return frames


def features(primary, vocals, frames, rate, block_seconds):
    """Measure every 100 ms with filter context on either side of a block."""
    parts = []
    attacks = []
    phrases = []
    for first in range(0, frames, block_seconds * rate):
        last = min(frames, first + block_seconds * rate)
        left = max(0, first - 4 * rate)
        right = min(frames, last + 4 * rate)
        audio = read_audio(primary, left, right)
        music = audio.mean(axis=1)
        voice = read_audio(vocals, left, right).mean(axis=1)
        core = slice(first - left, last - left)
        levels = [
            level_frames(samples[core], rate)
            for samples in (music, voice, audio[:, 0] - audio[:, 1])
        ]
        for limits in ([30, 145], [300, 2000], [2600, 10000]):
            filtered = band_filter(music, rate, limits, "bandpass")
            levels.append(level_frames(filtered[core], rate))
        parts.append(numpy.column_stack(levels))
        if len(music) < rate:
            continue
        for attack in percussion_times(music, rate):
            moment = attack + left / rate
            if first <= moment * rate < last:
                attacks.append(moment)
        for start, end, notes in bass_phrases(music, rate):
            start += left / rate
            end += left / rate
            if first <= start * rate < last:
                phrases.append((start, end, [int(note) for note in notes]))
    return numpy.concatenate(parts), numpy.asarray(attacks), phrases


def boundaries(levels, roots):
    """Prefer changes in texture and singing, then quiet phrase boundaries."""
    volume, singing, width, bass, middle, treble = levels.T
    profiles = numpy.column_stack([volume, singing, width, bass, middle, treble])
    profiles = numpy.log1p(
        profiles / (numpy.percentile(profiles, 85, axis=0) + 1e-6) * 10
    )
    average = ndimage.uniform_filter1d(profiles, 18, axis=0, mode="nearest")
    change = numpy.zeros(len(volume))
    change[9:-9] = numpy.linalg.norm(average[18:] - average[:-18], axis=1)
    quiet = ndimage.gaussian_filter1d(singing + volume, 2)
    change += 0.7 * (1 - quiet / (quiet.max() + 1e-6))
    change[1:] += 0.35 * (roots[1:] != roots[:-1])
    points = [0]
    while len(volume) - points[-1] > 180:
        first = points[-1] + 65
        last = min(points[-1] + 180, len(volume) - 45)
        points.append(first + int(numpy.argmax(change[first:last])))
    points.append(len(volume))
    return points


def beat_period(attacks):
    if len(attacks) < 4:
        return 0.0
    intervals = numpy.diff(attacks)
    counts, edges = numpy.histogram(intervals, bins=numpy.arange(0.18, 1.04, 0.04))
    if counts.max() < max(2, len(intervals) * 0.16):
        return 0.0
    return float(edges[counts.argmax()] + 0.02)


def analyze(primary, vocals, frames, rate, block_seconds=30):
    levels, attacks, phrases = features(primary, vocals, frames, rate, block_seconds)
    roots = numpy.full(len(levels), -1)
    for start, end, notes in phrases:
        roots[round(start * 10) : round(end * 10)] = notes[0] % 12
    volume, singing, _width, bass, middle, _treble = levels.T
    ratio = 20 * numpy.log10((middle + 1e-6) / (bass + 1e-6))
    reference = max(float(numpy.percentile(volume, 85)), 0.001)
    # Compare harmonic fingerprints and texture, independent of loudness.
    ranges = list(pairwise(boundaries(levels, roots)))
    fingerprints = []
    for first, last in ranges:
        notes = roots[first:last]
        histogram = numpy.bincount(notes[notes >= 0], minlength=12) / len(notes)
        texture = numpy.median(
            levels[first:last, [2, 5]] / (volume[first:last, None] + 1e-5), axis=0
        )
        fingerprints.append(numpy.r_[histogram, numpy.minimum(texture, 1) * 0.4])
    sections = []
    for index, (first, last) in enumerate(ranges):
        distances = numpy.linalg.norm(
            numpy.asarray(fingerprints) - fingerprints[index], axis=1
        )
        related = [
            int(other)
            for other in distances.argsort()
            if other != index and distances[other] < 0.38
        ][:4]
        # Favor similar instrumental passages. Cap the target so bright solos
        # cannot dictate the entire arrangement.
        examples = []
        for other in [index, *related]:
            start, end = ranges[other]
            reliable = (singing[start:end] < reference * 0.15) & (
                bass[start:end] > reference * 0.25
            )
            examples.extend(ratio[start:end][reliable])
        target = (
            float(numpy.clip(numpy.median(examples), -5.5, -4))
            if len(examples) >= 12
            else -5.5
        )
        local_attacks = attacks[(attacks >= first / 10) & (attacks < last / 10)]
        confidence = float(numpy.mean(roots[first:last] >= 0))
        sections.append(
            Section(
                first * rate // 10,
                min(frames, last * rate // 10),
                target,
                beat_period(local_attacks),
                related,
                confidence,
            )
        )
    return sections, attacks, phrases, reference
