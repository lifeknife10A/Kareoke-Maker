"""Small deterministic stereo instruments for the optional rich mix."""

import numpy
from scipy import signal


def ramp(position):
    return 0.5 - 0.5 * numpy.cos(numpy.pi * numpy.clip(position, 0, 1))


def phase_for(notes, sample_rate):
    frequencies = 440 * 2 ** ((notes - 69) / 12)
    return 2 * numpy.pi * numpy.cumsum(frequencies) / sample_rate


def place(track, first_sample, sound, pan):
    count = min(len(sound), len(track) - first_sample)
    if count > 0:
        track[first_sample : first_sample + count] += sound[
            :count, None
        ] * numpy.sqrt([1 - pan, 1 + pan])


def add_strings(track, sample_rate, start, end, notes):
    """Three gently detuned players per pitch with overlapping bow fades."""
    duration = end - start + 0.45
    time = numpy.arange(round(sample_rate * duration)) / sample_rate
    envelope = ramp(time / 0.46) * ramp((duration - time) / 0.62)
    for position, note in enumerate(notes):
        sound = numpy.zeros_like(time)
        for player, detuning in enumerate([-0.055, 0.0, 0.055]):
            vibrato = 0.04 * numpy.sin((28 + player) * time + position)
            phase = phase_for(note + detuning + vibrato, sample_rate)
            weights = [1, 0.59, 0.37, 0.29, 0.14, 0.11, 0.067, 0.05, 0.035]
            for harmonic, weight in enumerate(weights, 1):
                sound += weight * numpy.sin(harmonic * phase + 2 * player + harmonic)
        first = round(max(0, start - 0.15 + position * 0.045) * sample_rate)
        strength = [0.109, 0.124, 0.068][position]
        place(
            track, first, sound * envelope * strength, [-0.5, 0.48, -0.21][position]
        )


def add_pluck(track, sample_rate, picking, notes, variation=0):
    """Pick a short arpeggio within one measured bass phrase."""
    if not picking:
        return
    root = notes[0]
    higher = notes[1] if len(notes) > 1 and notes[1] < root + 12 else root + 12
    top = max(root + 12, notes[-1])
    patterns = [
        [root, higher, root + 12, top, higher, root + 12],
        [root, root + 12, higher, top, root + 12, higher],
        [higher, root, root + 12, higher, top, root + 12],
    ]
    pattern = patterns[variation % len(patterns)]
    time = numpy.arange(round(2.1 * sample_rate)) / sample_rate
    envelope = ramp(time / 0.003) * ramp((time[-1] - time) / 0.2)
    bend = 0.08 * numpy.exp(-time / 0.043)
    for index, moment in enumerate(picking):
        note = pattern[index]
        phase = phase_for(note + bend, sample_rate)
        sound = numpy.zeros_like(time)
        for harmonic in range(1, 17):
            weight = numpy.sin(0.19 * numpy.pi * harmonic) / harmonic**1.24
            decay = numpy.exp(-time * (1.8 + 0.49 * harmonic + 0.032 * harmonic**2))
            wave = harmonic * phase * numpy.sqrt(1 + 0.000062 * harmonic**2)
            sound += (
                weight * decay * (numpy.sin(wave) + 0.25 * numpy.sin(0.998 * wave))
            )
        first = round(moment * sample_rate)
        pan = -0.42 if index % 2 == 0 else 0.39
        strength = [0.85, 0.57, 0.7, 0.6, 0.49, 0.43][index]
        place(track, first, sound * envelope * strength, pan)


def add_guide(track, sample_rate, times, notes):
    """Synthesize a breath-softened melody from pitch only."""
    duration = times[-1] - times[0]
    time = numpy.arange(round(duration * sample_rate)) / sample_rate
    pitch = numpy.interp(time, times - times[0], notes)
    pitch += 0.055 * numpy.sin(30 * time) * ramp(time / 0.36)
    phase = phase_for(pitch, sample_rate)
    wave = numpy.sin(phase) + 0.18 * numpy.sin(2 * phase + 0.61)
    wave += 0.075 * numpy.sin(3 * phase - 0.34)
    random = numpy.random.default_rng(round(times[0] * sample_rate))
    coefficients = signal.butter(
        2, [1300, 5300], btype="bandpass", fs=sample_rate, output="sos"
    )
    air = signal.sosfilt(coefficients, random.normal(size=len(time)))
    wave += air * (0.055 + 0.1 * numpy.exp(-time / 0.08))
    envelope = ramp(time / 0.08) * ramp((duration - time) / 0.12)
    place(track, round(times[0] * sample_rate), wave * envelope * 0.29, 0.12)


def add_room(track, sample_rate):
    """Apply a short diffuse stereo tail only to the synthesized parts."""
    random = numpy.random.default_rng(460)
    time = numpy.arange(2 * sample_rate) / sample_rate
    coefficients = signal.butter(
        2, [230, 6200], btype="bandpass", fs=sample_rate, output="sos"
    )
    middle = track.mean(axis=1)
    for channel in range(2):
        impulse = random.normal(size=len(time)) * numpy.exp(-3.45 * time)
        impulse = signal.sosfilt(coefficients, impulse * ramp(time / 0.02))
        impulse /= numpy.linalg.norm(impulse)
        impulse = numpy.pad(impulse, (round(0.03 * sample_rate), 0))
        diffuse = 0.3 * track[:, channel] + 0.7 * middle
        echo = signal.oaconvolve(diffuse, impulse.astype("float32"))
        track[:, channel] += 0.4 * echo[: len(track)]
