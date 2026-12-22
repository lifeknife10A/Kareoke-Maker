"""Subtle accompaniment for vocal passages with a bass-heavy backing."""

from itertools import pairwise

import librosa
import numpy
from instruments import add_guide, add_pluck, add_room, add_strings
from scipy import ndimage, signal


def level_frames(audio, sample_rate, frames_per_second=10):
    frame_length = sample_rate // frames_per_second
    padding = -len(audio) % frame_length
    frames = numpy.pad(audio, (0, padding)).reshape(-1, frame_length)
    return numpy.sqrt(numpy.mean(frames**2, axis=1))


def smooth(values, seconds):
    return ndimage.gaussian_filter1d(values, seconds * 10, mode="nearest")


def expand(values, sample_count, sample_rate):
    positions = (numpy.arange(len(values)) + 0.5) * sample_rate / 10
    return numpy.interp(numpy.arange(sample_count), positions, values).astype(
        "float32"
    )


def band_filter(audio, sample_rate, cutoff, filter_type):
    coefficients = signal.butter(
        2, cutoff, btype=filter_type, fs=sample_rate, output="sos"
    )
    return signal.sosfiltfilt(coefficients, audio, axis=0).astype("float32")


def find_bass_notes(music, sample_rate):
    """Find stable low notes, rejecting broad drum attacks and ambiguous pitches."""
    analysis_rate = 4410
    reduced = signal.resample_poly(music, analysis_rate, sample_rate)
    frequencies, times, spectrum = signal.stft(
        reduced, analysis_rate, nperseg=2205, noverlap=1764, nfft=8820
    )
    magnitude = numpy.abs(spectrum[:2001])
    bass = magnitude[70:301]  # 35 to 150 Hz at 0.5 Hz spacing
    peak_indices = bass.argmax(axis=0) + 70
    pitch = librosa.hz_to_midi(frequencies[peak_indices])
    notes = numpy.rint(pitch).astype(int)
    peak_level = bass.max(axis=0)
    # A steady sinusoid concentrates its energy within a few frequency bins.
    concentration = peak_level**2 / (numpy.sum(bass**2, axis=0) + 1e-10)
    reliable = (
        (concentration > 0.037)
        & (numpy.abs(notes - pitch) < 0.4)
        & (peak_level > max(0.0005, numpy.percentile(peak_level, 90) * 0.07))
    )
    # A change of octave should not start a new chord.
    notes = 53 + (notes - 53) % 12
    notes[~reliable] = -1
    notes = ndimage.median_filter(notes, size=5)
    return times, notes, magnitude


def bass_phrases(music, sample_rate):
    """Group sustained pitches and line up repeated notes with bass attacks."""
    times, notes, magnitude = find_bass_notes(music, sample_rate)
    bass = band_filter(music, sample_rate, [30, 145], "bandpass")
    envelope = ndimage.gaussian_filter1d(level_frames(bass, sample_rate, 100), 2)
    rise = envelope[8:] - envelope[:-8]
    peaks, _ = signal.find_peaks(
        rise, distance=85, prominence=numpy.percentile(envelope, 90) * 0.55
    )
    attacks = (peaks + 4) / 100
    changes = numpy.flatnonzero(numpy.diff(notes) != 0) + 1
    boundaries = numpy.r_[0, changes, len(notes)]
    for first, last in pairwise(boundaries):
        if notes[first] < 0 or last - first < 7:
            continue
        start = times[first]
        end = min(times[-1], last / 10)
        nearby = attacks[(attacks >= start - 0.45) & (attacks < start + 0.23)]
        next_attacks = attacks[(attacks > end - 0.16) & (attacks <= end + 0.45)]
        if len(next_attacks):
            end = next_attacks[0]
        if len(nearby):
            start = nearby[0]
        internal = attacks[(attacks > start + 0.8) & (attacks < end - 0.8)]
        starts = [start, *internal, end]
        for left, right in pairwise(starts):
            if right - left < 0.8:
                continue
            section = magnitude[:, round(left * 10) : round(right * 10)]
            yield left, right, supported_notes(notes[first], section)


def supported_notes(root, spectrum):
    """Only voice a fifth or third when that pitch is present in the backing."""
    levels = numpy.median(spectrum, axis=1)
    threshold = levels.max() * 0.035

    def strength(note):
        strongest = 0
        for octave in (-12, 0, 12):
            center = round(librosa.midi_to_hz(note + octave) * 2)
            if 240 <= center < len(levels) - 5:
                strongest = max(strongest, levels[center - 4 : center + 5].max())
        return strongest

    notes = [root]
    if strength(root + 7) > threshold:
        notes.append(root + 7)
    minor = strength(root + 3)
    major = strength(root + 4)
    if max(minor, major) > max(threshold, min(minor, major) * 2):
        notes.append(root + (15 if minor > major else 16))
    return notes


def percussion_times(music, sample_rate):
    high = band_filter(music, sample_rate, 2000, "highpass")
    level = level_frames(high, sample_rate, 100)
    rise = numpy.maximum(0, level[3:] - level[:-3])
    peaks, _ = signal.find_peaks(
        rise, distance=19, prominence=numpy.percentile(rise, 80)
    )
    return (peaks + 2) / 100


def picking_times(start, end, attacks):
    """Anchor the picking to real transients, skipping unsupported beats."""
    nearby = attacks[(attacks >= start - 0.05) & (attacks < end - 0.2)]
    if not len(nearby):
        return []
    count = min(6, 1 + len(nearby) // 3, max(1, round((end - start) / 0.63)))
    selected = []
    for beat in numpy.linspace(start, end, count, endpoint=False):
        closest = nearby[numpy.argmin(abs(nearby - beat))]
        if abs(closest - beat) < 0.16 and (
            not selected or closest > selected[-1] + 0.28
        ):
            selected.append(closest)
    return selected


def melody_phrases(voice, sample_rate):
    """Trace pitched singing and leave breaths and uncertain regions empty."""
    reduced = signal.resample_poly(voice, 11025, sample_rate)
    pitches, voiced, confidence = librosa.pyin(
        reduced, sr=11025, fmin=78, fmax=640, frame_length=1536, hop_length=128
    )
    accepted = numpy.flatnonzero(voiced & (confidence >= 0.10))
    gaps = numpy.flatnonzero(numpy.diff(accepted) > 13) + 1
    for group in numpy.split(accepted, gaps):
        if len(group) < 14:
            continue
        notes = librosa.hz_to_midi(pitches[group])
        notes = ndimage.median_filter(notes, size=7)
        # Choose one octave per phrase. Split large jumps instead of gliding
        # through them when the detector changes singer or register.
        jumps = numpy.flatnonzero(abs(numpy.diff(notes)) > 5) + 1
        for section in numpy.split(numpy.arange(len(group)), jumps):
            if len(section) < 14:
                continue
            melody = notes[section]
            melody += 12 * round((69 - numpy.median(melody)) / 12)
            # Smooth brief pitch wobbles but retain slides between sustained notes.
            centers = ndimage.median_filter(numpy.rint(melody), size=11)
            melody = ndimage.gaussian_filter1d(0.8 * centers + 0.2 * melody, 3)
            yield group[section] * 128 / 11025, melody


def reconstruction_levels(music, voice, sample_rate, reference=None):
    """Return 100 ms envelopes for balance, backing and melody guide."""
    volume = smooth(level_frames(music, sample_rate), 0.65)
    singing = smooth(level_frames(voice, sample_rate), 0.4)
    if reference is None:
        reference = max(0.001, numpy.percentile(volume, 85))
    activity = numpy.clip((singing / reference - 0.05) / 0.30, 0, 1)
    bass = band_filter(music, sample_rate, 145, "lowpass")
    presence = band_filter(music, sample_rate, [220, 2600], "bandpass")
    treble = band_filter(music, sample_rate, [2600, 10000], "bandpass")
    bass_level = smooth(level_frames(bass, sample_rate), 0.7)
    middle_level = smooth(level_frames(presence, sample_rate), 0.7)
    high_level = smooth(level_frames(treble, sample_rate), 0.6)
    need = numpy.clip((0.70 - middle_level / (bass_level + 1e-7)) / 0.36, 0, 1)
    # Protect deliberately bare verses, drum breaks and unaccompanied singing.
    texture = numpy.clip((high_level / reference - 0.00045) / 0.0019, 0, 1)
    fullness = numpy.clip((volume / reference - 0.07) / 0.24, 0, 1)
    # A short break between two full phrases can carry the soft strings
    # across it. Keep long sparse verses and the ends of the song bare.
    surrounding = ndimage.grey_closing(texture, size=100, mode="constant")
    short_break = numpy.maximum(0, surrounding - texture)
    texture += 0.66 * short_break
    balance = smooth(activity * need * texture * fullness, 0.35)
    # Support softer verses without bringing quiet pauses up to chorus level.
    local_level = numpy.sqrt(reference * numpy.minimum(volume, reference))
    backing = balance * local_level
    # Let the melody bridge a short rest only if music continues nearby.
    nearby = ndimage.maximum_filter1d(volume, size=33)
    support = numpy.clip(nearby / reference - 0.15, 0, 1)
    guide = smooth(activity * need, 0.3) * numpy.maximum(
        local_level * fullness, 0.55 * reference * support
    )
    guide *= 0.4 + 0.6 * texture
    return balance, backing, guide


def solo_confidence(music, voice, other_music, sample_rate):
    """Find sustained, quiet parts that only the first model calls vocals."""
    # Both separators split the same mixture into complementary stems.
    other_voice = music + voice - other_music
    music_level = smooth(level_frames(music, sample_rate), 0.25)
    vocal_level = smooth(level_frames(voice, sample_rate), 0.25)
    other_level = smooth(level_frames(other_voice, sample_rate), 0.25)
    possible_solo = (
        (vocal_level > 0.001)
        & (vocal_level < music_level * 0.4)
        & (other_level < vocal_level * 0.15)
    )
    sustained = ndimage.binary_opening(possible_solo, structure=numpy.ones(16))
    # A solo can start under the fading last syllable. Follow its onset
    # backwards only while both vocal estimates remain well below the music.
    quiet = numpy.maximum(vocal_level, other_level) < 0.27 * music_level
    for first in numpy.flatnonzero(numpy.diff(sustained.astype(int)) == 1):
        for position in range(first, max(-1, first - 35), -1):
            if not quiet[position]:
                break
            sustained[position] = True
    return smooth(sustained.astype("float32"), 0.35)


def reconstruct(primary, secondary, vocals, sample_rate, include_guide=True):
    if len(primary) < sample_rate or not numpy.any(vocals):
        return primary.copy()
    voice = vocals.mean(axis=1)
    music = primary.mean(axis=1)
    solo = solo_confidence(music, voice, secondary.mean(axis=1), sample_rate)
    if numpy.any(solo):
        crossfade = expand(solo, len(primary), sample_rate)
        primary = primary + crossfade[:, None] * (secondary - primary)
        music = primary.mean(axis=1)
        voice *= 1 - crossfade

    balance, backing, guide = reconstruction_levels(music, voice, sample_rate)
    if max(balance.max(), guide.max()) < 1e-5:
        return primary.copy()

    result = restore_balance(primary, secondary, voice, balance, sample_rate)
    additions = numpy.zeros_like(primary)
    attacks = percussion_times(music, sample_rate)
    for start, end, notes in bass_phrases(music, sample_rate):
        if backing[round(start * 10) : round(end * 10)].max() < 0.0005:
            continue
        add_strings(additions, sample_rate, start, end, notes)
        picking = picking_times(start, end, attacks)
        add_pluck(additions, sample_rate, picking, notes)
    additions *= expand(backing, len(primary), sample_rate)[:, None]
    if include_guide and guide.max() > 0.0005:
        melody = numpy.zeros_like(primary)
        for times, notes in melody_phrases(voice, sample_rate):
            add_guide(melody, sample_rate, times, notes)
        additions += melody * expand(guide, len(primary), sample_rate)[:, None]
    if numpy.any(additions):
        add_room(additions, sample_rate)
        result += additions
    return result


def restore_balance(primary, secondary, voice, balance, sample_rate):
    music = primary.mean(axis=1)
    amount = expand(balance, len(primary), sample_rate)[:, None]
    combined = primary + 0.15 * amount * (secondary - primary)
    bass = band_filter(combined, sample_rate, 145, "lowpass")
    upper = combined - band_filter(combined, sample_rate, 370, "lowpass")
    # At full strength, keep the lows near their original level and bring
    # the upper accompaniment forward by about 3 dB.
    result = combined + amount * (0.31 * combined - 0.43 * bass + 0.10 * upper)
    return clean_exposed(result, combined, music, voice, sample_rate)


def clean_exposed(result, combined, music, voice, sample_rate, sustained_only=False):
    # Fade faint midrange spill when the singer is almost entirely alone.
    # Keep the low notes intact and never subtract the vocal waveform.
    singing = level_frames(voice, sample_rate)
    # Consonants can fall between two voiced frames.
    singing = numpy.maximum(singing, smooth(singing, 0.38))
    relative_level = level_frames(music, sample_rate) / (singing + 1e-7)
    exposed = (singing > 0.005) & (relative_level < 0.2)
    if numpy.any(exposed):
        # Protect bright percussion fills during a brief vocal pause.
        bright = level_frames(
            band_filter(music, sample_rate, 3000, "highpass"), sample_rate
        )
        spill = exposed & (bright < numpy.maximum(0.0004, 0.003 * singing))
        if sustained_only:
            # Short dips are common around drum fills and backing solos.
            spill = ndimage.binary_opening(spill, structure=numpy.ones(12))
        reduction = smooth(spill.astype("float32"), 0.2)
        middle = combined.mean(axis=1)
        spill_band = band_filter(middle, sample_rate, 220, "highpass")
        attenuation = 0.92 * expand(reduction, len(result), sample_rate)
        result -= (attenuation * spill_band)[:, None]

    return result
