"""Notes, test tones and a plucked-string model to calibrate the tuner against.

Equal temperament puts note m (a MIDI number, A4 = 69) at 440 · 2^((m − 69)/12) Hz, so the distance between two
frequencies in cents is 1200 · log2(f / g). One cent is 1/100 of a semitone, about 0.06 % in frequency; a good
tuner reads to within a cent or two.

The string model is additive synthesis of a real string's spectrum rather than a pure tone, because the hard cases
for pitch detection live in that spectrum:

* Inharmonicity. A stiff string's partials run sharp: f_n = n f0 √(1 + B n²) (Fletcher). B is around 10⁻⁵–10⁻⁴
  on a guitar, which puts the 10th partial a few cents high.
* A weak fundamental. A plucked low E radiates its 2nd and 3rd harmonics much more strongly than its 82 Hz
  fundamental (small body, pickup position). A detector that looks for the biggest spectral peak reads an octave
  or a twelfth too high.
* Pluck position. Plucking at a fraction p of the length gives partial n an amplitude ∝ sin(nπp)/n²; at
  p = 1/5 every 5th partial is missing.
"""

from __future__ import annotations

import numpy as np

A4 = 440.0
NAMES = ("C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B")

# Standard tuning, low to high. Frequencies are the equal-tempered notes E2 A2 D3 G3 B3 E4.
STRINGS = (("E2", 40), ("A2", 45), ("D3", 50), ("G3", 55), ("B3", 59), ("E4", 64))


def midi_to_freq(m):
    return A4 * 2.0 ** ((np.asarray(m, float) - 69.0) / 12.0)


def freq_to_midi(f):
    return 69.0 + 12.0 * np.log2(np.asarray(f, float) / A4)


def cents(f, ref):
    """How far f is above ref, in cents."""
    return 1200.0 * np.log2(np.asarray(f, float) / np.asarray(ref, float))


def note_name(m: int) -> str:
    m = int(m)
    return f"{NAMES[m % 12]}{m // 12 - 1}"


def nearest_note(f: float) -> dict:
    """The equal-tempered note nearest f, and how far off f is."""
    m = int(np.round(freq_to_midi(f)))
    target = float(midi_to_freq(m))
    return {"midi": m, "name": note_name(m), "target": target, "cents": float(cents(f, target))}


def string_freqs() -> dict:
    return {name: float(midi_to_freq(m)) for name, m in STRINGS}


# ---------------------------------------------------------------------------------------------------------------
# Test signals


def sine(f: float, seconds: float, rate: float, amp: float = 0.5, phase: float = 0.0) -> np.ndarray:
    t = np.arange(int(round(seconds * rate))) / rate
    return amp * np.sin(2 * np.pi * f * t + phase)


def noise(seconds: float, rate: float, amp: float = 0.25, seed: int = 0) -> np.ndarray:
    return amp * np.random.default_rng(seed).standard_normal(int(round(seconds * rate)))


def exp_sweep(f1: float, f2: float, seconds: float, rate: float, amp: float = 0.5) -> np.ndarray:
    """Exponential sine sweep (Farina, 2000): instantaneous frequency rises from f1 to f2 at a constant number of
    octaves per second, so every octave gets the same energy and the inverse filter is simple."""
    t = np.arange(int(round(seconds * rate))) / rate
    k = np.log(f2 / f1)
    return amp * np.sin(2 * np.pi * f1 * seconds / k * (np.exp(t * k / seconds) - 1.0))


def pluck(
    f0: float,
    seconds: float,
    rate: float,
    *,
    inharmonicity: float = 0.0,
    pluck_at: float = 0.2,
    fundamental_db: float = 0.0,
    decay: float = 1.5,
    brightness: float = 0.6,
    max_freq: float = 8000.0,
    amp: float = 0.4,
    seed: int = 0,
) -> np.ndarray:
    """A plucked string, built partial by partial.

    f0 is the string's nominal frequency; partial n sits at n f0 √(1 + B n²). fundamental_db scales partial 1 only
    (negative = weak fundamental). decay is the fundamental's 1/e time in seconds; higher partials die faster.
    """
    rng = np.random.default_rng(seed)
    n_samples = int(round(seconds * rate))
    t = np.arange(n_samples) / rate
    out = np.zeros(n_samples)
    limit = min(max_freq, 0.45 * rate)
    n = 1
    while True:
        fn = n * f0 * np.sqrt(1.0 + inharmonicity * n * n)
        if fn > limit:
            break
        a = np.sin(n * np.pi * pluck_at) / n ** (2.0 - brightness)
        if n == 1:
            a *= 10 ** (fundamental_db / 20)
        tau = decay / (1.0 + 0.25 * (n - 1) * (fn / 1000.0 + 0.3))
        if abs(a) > 1e-6:
            out += a * np.exp(-t / tau) * np.sin(2 * np.pi * fn * t + rng.uniform(0, 2 * np.pi))
        n += 1
    attack = np.minimum(1.0, t / 0.003)  # 3 ms, so the onset doesn't click
    out *= attack
    peak = np.max(np.abs(out))
    return amp * out / peak if peak > 0 else out


def first_partial(f0: float, inharmonicity: float) -> float:
    """Where the string's lowest partial actually sounds: f0 √(1 + B)."""
    return f0 * np.sqrt(1.0 + inharmonicity)


def guitar_riff(rate: float, seed: int = 3) -> np.ndarray:
    """A few seconds of plucked notes to run the effects on (an A minor arpeggio, let ring)."""
    notes = [(45, 0.0), (52, 0.35), (57, 0.7), (60, 1.05), (64, 1.4), (60, 1.75), (57, 2.1), (52, 2.45),
             (41, 2.9), (48, 3.25), (53, 3.6), (57, 3.95)]
    total = 5.6
    out = np.zeros(int(total * rate))
    for k, (m, at) in enumerate(notes):
        s = pluck(float(midi_to_freq(m)), total - at, rate, inharmonicity=6e-5, pluck_at=0.18 + 0.02 * (k % 3),
                  decay=1.1, amp=0.3, seed=seed + k)
        i = int(at * rate)
        out[i:] += s[: len(out) - i]
    return 0.8 * out / np.max(np.abs(out))
