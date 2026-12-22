"""Compare level-matched alternatives. Scores never reward a gain increase."""

from dataclasses import dataclass

import numpy
from accompaniment import band_filter, level_frames
from scipy import signal


def energy(audio):
    return float(numpy.sqrt(numpy.mean(audio**2)))


def decibels(value):
    return float(20 * numpy.log10(max(value, 1e-8)))


@dataclass
class Measurements:
    balance: float
    width: float
    envelope: numpy.ndarray
    attacks: numpy.ndarray
    leak: float
    mono: numpy.ndarray


def measure(audio, voice_band, rate):
    mono = audio.mean(axis=1)
    bass = band_filter(mono, rate, [30, 145], "bandpass")
    middle = band_filter(mono, rate, [300, 2000], "bandpass")
    balance = decibels(energy(middle)) - decibels(energy(bass))
    width = energy(audio[:, 0] - audio[:, 1]) / (energy(audio) + 1e-8)
    envelope = level_frames(mono, rate)
    bright = band_filter(mono, rate, 2200, "highpass")
    attacks = numpy.maximum(0, numpy.diff(level_frames(bright, rate, 100)))
    # Coherent sound in the vocal range during loud syllables suggests
    # leakage. An independent guide playing the same pitch is not coherent.
    voice_levels = level_frames(voice_band, rate)
    product = middle * voice_band
    framed = numpy.pad(product, (0, -len(product) % (rate // 10)))
    overlap = framed.reshape(-1, rate // 10).mean(axis=1)
    active = voice_levels > max(0.002, voice_levels.max() * 0.15)
    # Random phase agreement cancels across syllables. Copied vocal audio
    # has consistent polarity over successive frames.
    projection = overlap / (voice_levels + 1e-8)
    leak = (
        abs(float(numpy.mean(projection[active]))) / (energy(mono) + 1e-8)
        if active.any()
        else 0
    )
    return Measurements(balance, width, envelope, attacks, leak, mono)


def score(reference, candidate, target, support, recovery=0):
    # Compare only a deficit. An already bright section needs no extra points.
    deficit = max(0, target - reference.balance)
    improvement = candidate.balance - reference.balance
    distance = abs(improvement - deficit)
    level_error = energy(candidate.envelope - reference.envelope) / (
        energy(reference.envelope) + 1e-8
    )
    attack_error = energy(candidate.attacks - reference.attacks) / (
        energy(reference.attacks) + 0.005 * energy(reference.mono) + 1e-6
    )
    if candidate.leak > reference.leak + 0.035:
        return None, "increased vocal spill"
    if level_error > 0.38 or attack_error > 1.5:
        return None, "lost dynamics or attacks"
    if improvement > deficit + 4:
        return None, "excessive midrange"
    # Penalise a missing solo when both the level and the model disagreement
    # support recovery. Never award extra points for exceeding the target.
    fit = 35 - 10 * (1 - support) - 12 * recovery
    clarity = 30 - min(30, 2.9 * distance)
    dynamics = 20 - min(20, 13 * level_error + 3 * attack_error)
    stereo = 15 - min(15, 5 * abs(candidate.width - reference.width))
    return [round(float(value), 3) for value in (fit, clarity, dynamics, stereo)], None


def choose(original, voice, candidates, rate, target, missing_solo=False):
    """Candidates arrive one at a time, from least to most intervention."""
    original_level = energy(original)
    voice_band = band_filter(voice, rate, [300, 2000], "bandpass")
    reference = measure(original, voice_band, rate)
    ratings = {}
    winner = "original"
    best = original
    best_score = -1
    for name, audio, support in candidates:
        if audio.shape != original.shape or not numpy.isfinite(audio).all():
            ratings[name] = {"reject": "invalid samples"}
            continue
        if name != "original" and numpy.array_equal(audio, original):
            ratings[name] = {"duplicate": "original"}
            continue
        if name == "original":
            measured = reference
        else:
            level = energy(audio)
            if min(original_level, level) < 1e-7:
                ratings[name] = {"reject": "silence"}
                continue
            matched = audio * (original_level / level)
            measured = measure(matched, voice_band, rate)
            if energy(measured.mono - reference.mono) > 0.05 * original_level:
                peak = signal.correlate(measured.mono, reference.mono, method="fft")
                if abs(int(peak.argmax()) - len(reference.mono) + 1) > rate * 0.01:
                    ratings[name] = {"reject": "timing"}
                    continue
        points, reason = score(
            reference,
            measured,
            target,
            support,
            int(missing_solo and name == "original"),
        )
        if reason:
            ratings[name] = {"reject": reason}
            continue
        total = round(sum(points), 3)
        ratings[name] = {
            "score": total,
            "components": points,
            "balance": round(measured.balance, 2),
        }
        margin = 5 if winner == "original" else 0.5
        if total > best_score + margin:
            winner = name
            best_score = total
            best = audio
    if best_score < 0:
        raise ValueError("No valid mix for this passage")
    return winner, best, ratings


def transition(previous, following):
    """Join two renders of the same time range with complementary gains."""
    count = len(previous)
    progress = numpy.linspace(0, 1, count, dtype="float32")
    weight = (0.5 - 0.5 * numpy.cos(numpy.pi * progress))[:, None]
    # Match only the overlap, easing back to the actual performance level.
    ratio = (energy(previous) + 1e-6) / (energy(following) + 1e-6)
    adjustment = numpy.clip(ratio, 0.89, 1.12) - 1
    joined = previous * (1 - weight) + following * weight * (
        1 + adjustment * (1 - weight)
    )
    if not numpy.isfinite(joined).all():
        raise ValueError("Invalid mix transition")
    return joined
