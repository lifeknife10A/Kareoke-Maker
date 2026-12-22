"""Render bounded passages and compare the five V2 alternatives."""

from dataclasses import asdict

import numpy
import soundfile
from accompaniment import (
    clean_exposed,
    expand,
    level_frames,
    melody_phrases,
    picking_times,
    reconstruction_levels,
    restore_balance,
    smooth,
    solo_confidence,
)
from instruments import add_guide, add_pluck, add_room, add_strings
from mix_selection import choose, energy, transition
from song_analysis import analyze, check_stems, read_audio

RATE = 44100


def alternatives(primary, secondary, voice, section, start, analysis, include_guide):
    _sections, attacks, phrases, reference = analysis
    yield "original", primary, 1.0
    if len(primary) < RATE or not numpy.any(primary) or not numpy.any(voice):
        for name in ("restored", "subtle", "balanced", "expressive"):
            yield name, primary, 1.0
        return

    music = primary.mean(axis=1)
    balance, backing, guide = reconstruction_levels(music, voice, RATE, reference)
    # Still compare light restoration and orchestration in a full arrangement.
    singing = smooth(level_frames(voice, RATE), 0.35)
    volume = smooth(level_frames(music, RATE), 0.4)
    activity = numpy.clip((singing / reference - 0.05) / 0.3, 0, 1)
    activity *= numpy.clip(volume / reference, 0, 1)
    balance = numpy.maximum(balance, 0.15 * activity)
    # Preserve the space around a solo voice when the backing has no attacks.
    texture = smooth(level_frames(numpy.diff(music, prepend=music[:1]), RATE), 0.5)
    presence = numpy.clip((texture / reference - 0.002) / 0.006, 0, 1)
    backing = numpy.maximum(backing, 0.22 * activity * volume * presence)
    guide = numpy.maximum(guide, 0.20 * activity * volume)
    restored = restore_balance(primary, secondary, voice, balance, RATE)
    yield "restored", restored, 1.0

    strings = numpy.zeros_like(primary)
    plucks = numpy.zeros_like(primary)
    upper = numpy.zeros_like(primary)
    offset = start / RATE
    for left, right, notes in phrases:
        if right < offset or left >= offset + len(primary) / RATE:
            continue
        left = max(left, offset)
        right = min(right, offset + len(primary) / RATE)
        if right - left < 0.35:
            continue
        add_strings(strings, RATE, left - offset, right - offset, notes)
        picking = picking_times(left, right, attacks)
        # Related passages use the same pitch-based pattern. Denser rhythms
        # can support more attacks than a slow, sparse phrase.
        if section.beat_seconds > 0.48:
            picking = picking[::2]
        variation = notes[0] % 3 if section.related else len(picking) % 3
        add_pluck(
            plucks,
            RATE,
            [time - offset for time in picking if time >= offset],
            notes,
            variation,
        )
        if len(notes) > 1:
            add_strings(upper, RATE, left - offset, right - offset, [notes[0] + 12])
    scale = expand(backing, len(primary), RATE)[:, None]
    strings *= scale
    plucks *= scale
    upper *= scale
    melody = numpy.zeros_like(primary)
    if include_guide and guide.max() > 0.0005:
        for times, notes in melody_phrases(voice, RATE):
            add_guide(melody, RATE, times, notes)
        melody *= expand(guide, len(primary), RATE)[:, None]
    # Dry and wet layers share one envelope. Suppress tails in actual silence.
    audible = expand(numpy.clip(volume / reference * 20, 0, 1), len(primary), RATE)[
        :, None
    ]
    for name, strength, picking, high, cue in [
        ("subtle", 0.62, 0, 0, 0.55),
        ("balanced", 1.02, 1.0, 0, 1.0),
        ("expressive", 1.21, 1.14, 0.65, 1.07),
    ]:
        additions = strength * strings + picking * plucks + high * upper + cue * melody
        if numpy.any(additions):
            add_room(additions, RATE)
        support = 1 - (1 - section.confidence) * strength * 0.28
        yield name, restored + additions * audible, support


def render_section(paths, section, frames, analysis, include_guide, overlap):
    primary_path, secondary_path, vocal_path = paths
    first = max(0, section.start - 5 * RATE)
    last = min(frames, section.end + 5 * RATE)
    primary = read_audio(primary_path, first, last)
    secondary = read_audio(secondary_path, first, last)
    voice = read_audio(vocal_path, first, last).mean(axis=1)
    solo = solo_confidence(primary.mean(axis=1), voice, secondary.mean(axis=1), RATE)
    recovery = expand(solo, len(primary), RATE)
    start = max(0, section.start - overlap) - first
    end = min(frames, section.end + overlap) - first
    core = slice(start, end)
    recovered = primary + recovery[:, None] * (secondary - primary)
    voice *= 1 - recovery
    original = primary[core]

    def candidates():
        for name, audio, support in alternatives(
            recovered, secondary, voice, section, first, analysis, include_guide
        ):
            yield name, original if name == "original" else audio[core], support

    name, best, ratings = choose(
        original,
        voice[core],
        candidates(),
        RATE,
        section.target,
        bool(recovery[core].mean() > 0.12),
    )
    report = asdict(section)
    if name == "original" and len(primary) >= RATE:
        # Leave the losing candidates out of the result. Only suppress a
        # sustained exposed center-channel remnant on this untouched stem.
        cleaned = clean_exposed(
            primary.copy(),
            primary,
            primary.mean(axis=1),
            voice,
            RATE,
            sustained_only=True,
        )
        best = cleaned[core]
        report["exposed_cleanup"] = not numpy.array_equal(best, original)
    report.update(winner=name, candidates=ratings)
    return best.copy(), report


def reconstruct(source, primary, secondary, vocals, master, include_guide=True):
    paths = (primary, secondary, vocals)
    frames = check_stems(source, *paths, RATE)
    analysis = analyze(primary, vocals, frames, RATE)
    reports = []
    previous = None
    overlap = RATE // 2
    with soundfile.SoundFile(
        master, "w", samplerate=RATE, channels=2, subtype="FLOAT"
    ) as output:
        for section in analysis[0]:
            audio, report = render_section(
                paths, section, frames, analysis, include_guide, overlap
            )
            if previous is not None:
                count = len(previous)
                joined = transition(previous, audio[:count])
                # Retry once with a slower change around the quietest part
                # of the overlap if the first join creates a substantial dip.
                if energy(joined) < 0.85 * min(energy(previous), energy(audio[:count])):
                    midpoint = count // 2
                    width = count // 8
                    left, right = midpoint - width, midpoint + width
                    joined = numpy.concatenate(
                        [
                            previous[:left],
                            transition(previous[left:right], audio[left:right]),
                            audio[right:count],
                        ]
                    )
                    report["join_retry"] = True
                output.write(joined)
                audio = audio[count:]
            if section.end < frames:
                previous = audio[-2 * overlap :].copy()
                audio = audio[: -2 * overlap]
            output.write(audio)
            reports.append(report)
        if output.tell() != frames:
            raise ValueError("Section stitching changed the song duration")
    return reports
