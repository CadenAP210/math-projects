# Strobe tuner and effects

A guitar tuner and a set of audio effects, designed from filter mathematics and built from scratch in Python and
NumPy. The page runs all of it in the browser through Pyodide, with a strobe tuner on your microphone.

What's built:

- **Test signals:** an equal-tempered note library, sine tones, exponential sweeps, and a plucked-string model.
  The string model includes stiffness (inharmonicity), pluck position and a weak fundamental.
- **Pitch detection:**
  - FFT peak;
  - autocorrelation, both plain and unbiased;
  - YIN, with all four of its steps;
  - a block-by-block tuner with median smoothing.
- **Filters:** low-pass, high-pass, peaking and shelf biquads from analog prototypes by the prewarped bilinear
  transform. They are checked against the Audio EQ Cookbook and `scipy.signal.bilinear`. A block state-space
  filter runs them about 30× faster than a per-sample loop, matching `scipy.signal.lfilter` to 1e-13.
- **Effects:**
  - a five-band parametric equaliser;
  - a feedback echo with a darkening low-pass in the loop;
  - convolution reverb, by FFT overlap-add and by uniformly partitioned convolution for live use;
  - room impulse responses from the image-source method, or from a clap you record.
- **Measurement:** frequency response from white noise (Welch H1 estimator) and from an exponential sweep (Farina).
- **Stretch goal, pitch correction:** a phase-locked phase vocoder (Laroche–Dolson) with formant preservation,
  YIN tracking, scale snapping with hysteresis, and a streaming version that runs live.
- **Live tools:** a terminal tuner and live pitch correction with `sounddevice`.

The microcontroller port (step 5 of the brief) is not built.

## Running it

```
pip install numpy pytest scipy matplotlib sounddevice
python -m pytest                       # 73 tests, about 3 s
python scripts/analyze.py              # every number below, plus results/*.png
python -m tunefx.live tuner            # pluck a string near the microphone
python -m tunefx.live tuner --method fft   # watch the FFT-peak method jump octaves on a low E
python -m tunefx.live correct --key A --scale minor   # sing, with headphones on
python serve.py                        # from the repo root, then open /26-audio-tuner/web/
```

## Pitch

A note in equal temperament is 440 · 2^((m − 69)/12) Hz. One cent is 1/1200 of an octave, about 0.06% in
frequency.

**FFT peak.** Window the frame, zero-pad it, and take the tallest bin between 60 and 1200 Hz, refined by a parabola
through the log magnitudes. This finds the loudest *partial*, not the pitch.

**Autocorrelation.** r(τ) = Σ x_j x_{j+τ} peaks at multiples of the period T. Over a frame of N samples, the sum
at lag τ has only N − τ terms, so r is tilted down with lag. That tilt keeps the peak at T above the peaks at 2T
and 3T. It also drags the peak early, so plain autocorrelation reads sharp (+4 cents on a low E). Dividing by
N − τ removes the tilt, but then the peaks at T, 2T and 3T are equally tall and noise picks among them.

**YIN** (de Cheveigné and Kawahara, 2002):

1. Difference function. d(τ) = Σ_{j<W} (x_j − x_{j+τ})² = e(0) + e(τ) − 2r(τ). The energies e come from a running
   sum of squares and the cross term from one FFT, so the whole curve costs O(N log N). Every lag sums over the
   same W samples, so there is no tilt.
2. Cumulative mean normalisation. d′(τ) = d(τ) · τ / Σ_{j≤τ} d(j), with d′(0) = 1.
3. Absolute threshold. Take the *first* lag where d′ < 0.12, then walk to the bottom of that dip. The dip at 2T is
   as deep as the one at T, but T comes first. This is the fix for octave errors.
4. Parabolic interpolation for sub-sample accuracy. The depth d′(τ*) doubles as a confidence measure.

### Accuracy by string

Each string was synthesised 60 times. Each trial varied:

- tuning: up to ±30 cents out;
- pluck position: 8–30% of the length;
- stiffness: B = 2·10⁻⁵ to 1.2·10⁻⁴;
- fundamental: 6–24 dB weak on the wound strings E2, A2 and D3;
- noise: 30 dB below the signal.

Every detector read 2048-sample frames at 48 kHz, early, middle and late in the decay. That is 180 frames per
string per detector. Errors are measured against the string's lowest partial f0·√(1+B).

Each cell gives the median |error| of the frames that were not gross errors, then the share of gross errors (off by
more than 50 cents):

| String | FFT peak | Autocorrelation | Unbiased autocorrelation | YIN |
|---|---|---|---|---|
| E2 | – / 100% | 3.66¢ / 1% | 1.54¢ / 0% | 1.26¢ / 0% |
| A2 | 1.64¢ / 99% | 2.71¢ / 0% | 1.23¢ / 0% | 0.99¢ / 0% |
| D3 | 0.37¢ / 98% | 2.15¢ / 0% | 0.89¢ / 44% | 0.86¢ / 0% |
| G3 | 0.15¢ / 45% | 2.18¢ / 0% | 0.88¢ / 47% | 0.74¢ / 0% |
| B3 | 0.12¢ / 41% | 1.94¢ / 0% | 0.85¢ / 47% | 0.72¢ / 0% |
| E4 | 0.11¢ / 44% | 1.36¢ / 0% | 0.80¢ / 53% | 0.55¢ / 0% |

![Gross errors and median error by string](results/pitch_accuracy.png)

YIN put 100% of frames on every string within 5 cents.

- **The FFT peak** is precise when it finds the fundamental, but on a weak fundamental it reads the 2nd or 3rd
  harmonic.
- **Plain autocorrelation** never jumped an octave here but is biased sharp.
- **The unbiased version** fixes the bias but makes octave-low errors on half the frames of the plain strings.

YIN's remaining 0.5–1.3 cents is not detector error. A stiff string's upper partials run sharp, so the waveform
really does repeat slightly faster than its first partial. On ideal, perfectly flexible strings YIN reads within
0.04 cents on all six.

## Filters

Each analog prototype is written in normalised s, with Ω = 1 at the design frequency:

- low-pass: 1/(s² + s/Q + 1)
- high-pass: s²/(s² + s/Q + 1)
- peaking: (s² + sA/Q + 1)/(s² + s/(AQ) + 1), with A = 10^(gain/40)
- shelves: as in the cookbook

**The bilinear transform.** s = (1/K)(1 − z⁻¹)/(1 + z⁻¹) maps the jω axis onto the unit circle exactly once, so a
stable analog filter gives a stable digital one. It warps frequency, though: analog Ω lands at digital ω = 2
arctan(KΩ). Prewarping with K = tan(ω₀/2) puts Ω = 1 at exactly ω₀. Clearing the (1 + z⁻¹)² denominator turns
c₀ + c₁s + c₂s² into

  (c₀K² + c₁K + c₂) + (2c₀K² − 2c₂)z⁻¹ + (c₀K² − c₁K + c₂)z⁻².

These coefficients match the Audio EQ Cookbook's closed forms to 1e-12 for all five kinds.

**The z-plane.** On the unit circle, |H| is the product of distances to the zeros divided by the product of
distances to the poles. A pole close to the circle therefore makes a resonance at its angle. The filter is stable
exactly when both poles are inside.

**Running it fast.** y[n] = Σ b_i x[n−i] − a₁y[n−1] − a₂y[n−2] is split in two. The FIR part is one vectorised
convolution. The all-pole part is linear, so over a block of L samples it is

  y_block = T·v_block + g₁·y[−1] + g₂·y[−2],

where T is the L×L lower-triangular Toeplitz matrix of the impulse response. All blocks' T·v is one matrix product,
and only a 2-number state is carried from block to block. Results:

- one second of audio in 0.8 ms, against 12.7 ms for the per-sample loop;
- matches `scipy.signal.lfilter` to 1e-13;
- identical whether the signal is fed whole or in uneven chunks.

### Measured against theory

Every filter was measured two ways. The first drove it with 4 s of white noise and estimated H = S_xy / S_xx with
8192-point Welch segments. The second used a 3 s exponential sweep, deconvolved with the inverse sweep and divided
by a wire measured the same way. The table gives the largest difference from |H(e^{jω})| between 40 Hz and 16 kHz,
wherever the response is above −40 dB.

| Filter | Sweep | Noise |
|---|---|---|
| Low-pass 1 kHz, Q 0.707 | 0.030 dB | 0.010 dB |
| High-pass 200 Hz, Q 0.707 | 0.123 dB | 0.219 dB |
| Peaking 2 kHz, Q 2, +9 dB | 0.001 dB | 0.006 dB |
| Low shelf 150 Hz, −6 dB | 0.013 dB | 0.023 dB |
| High shelf 6 kHz, +6 dB | 0.000 dB | 0.001 dB |

![Transfer function against both measurements](results/response.png)

The high-pass row is worst because its slope at 40 Hz is steep compared with the analysis bins (5.9 Hz), and the
window smears it. The page runs the same check on the browser's audio thread, the JavaScript worklet executing the
Python-designed coefficients one sample at a time. With 16384-point segments it matched the transfer function to
0.018 dB in my test.

## Effects

**Echo.** The echo is y[n] = x[n] + g·w[n − D], where w is a one-pole low-pass of y, so each repeat is darker than
the last. Its transfer function is 1/(1 − g z^{−D} L(z)). Without the low-pass, its D poles sit evenly round a circle
of radius g^{1/D}, a comb with peaks every rate/D Hz. Because |L| ≤ 1, |g| < 1 keeps the loop stable. y[n] only
looks D samples back, so a whole D-sample chunk is computed at once from the chunk before it. The result matches a
per-sample loop to 1e-15.

**Reverb.** Reverb is convolution with a room's impulse response. Zero-padding to len(x) + len(h) − 1 makes the
FFT's circular convolution equal the linear one. Overlap-add with blocks about as long as h is used for renders.

For live use, uniformly partitioned convolution splits h into P blocks of B samples. Each output block is
Σ_p X_{k−p}·H_p over a frequency-domain delay line, overlap-save, with B samples of latency. Both match
`np.convolve` to 1e-10, including the tail. For a 1.2 s room at B = 256 (293 partitions), one block costs 0.17 ms in
CPython. The budget is 5.3 ms, and direct convolution of the same block takes 2.1 ms.

**Rooms.** The image-source method (Allen and Berkley) places images at 2nL ± s on each axis, after |2n| or
|2n − 1| reflections. Each image contributes β^k/(4πr) at r/c seconds, with β = √(1 − α) and α from Sabine's
RT60 = 0.161 V/(S α). After 120 ms a decaying, darkening noise tail takes over.

- The direct path arrives within 2 samples of distance/c.
- The decay measured back from the impulse response by Schroeder integration (T20) is within 20% of the RT60
  asked for.
- A recorded clap is trimmed at its onset and at the −60 dB point of its energy decay.

## Pitch correction (stretch goal)

**The phase vocoder.** A sinusoid's phase advances by ωR between STFT frames R samples apart. The bin only gives ω
to within rate/N ≈ 23 Hz, but the phase gives it exactly:

  ω = 2πk/N + princarg(φ_m − φ_{m−1} − 2πkR/N) / R.

**The shift** (Laroche and Dolson, 1999). For each spectral peak:

1. Move the peak, with the bins of its region of influence, to bin round(r·k).
2. Give it the synthesis phase θ_m = θ_{m−1} + r·ω·R.
3. Rotate the whole region by the same angle (phase locking), which avoids the smeared sound of a bin-by-bin
   vocoder.

The frequency is carried by the phase advance, so the integer bin shift doesn't quantise pitch.

- Shifts from −5 to +4 semitones land within 0.05 cents.
- At ratio 1 the output equals the input to 4e-13.
- Formant preservation divides out a cepstrally smoothed envelope before the shift and multiplies it back after.

**Correction.** YIN tracks the pitch and picks the nearest note in the key. There is a 15-cent hysteresis band, so a
singer wobbling across the midpoint between two notes doesn't make the target flip. The shift is smoothed by the
retune time.

The test singer is a synthetic voice with an "ah" vowel, scoops into each note, vibrato, and every note 15–35 cents
off. Measured by YIN, its median distance from C major goes from 24.6 cents to 3.3 cents. The 90th percentile goes
from 39.7 to 6.8 cents.

![Sung and corrected pitch](results/correction.png)

**Streaming.** The streaming corrector does one frame per 512-sample hop. It costs 0.27 ms of CPython per hop
against a 10.7 ms budget, with 32 ms of algorithmic latency. At strength 0 it reproduces the input exactly, delayed.

## The page

The hero is a strobe tuner: three rings of bands drift sideways in proportion to the cents error and stand still in
tune. The microphone (or a synthesised test string) feeds 1024-sample chunks to YIN in Pyodide. The panel beside it
shows the curve the chosen detector decided on. Turning on "weak fundamental" and choosing the FFT peak shows the
octave error happen live.

- **Accuracy:** the table above, plus a "your guitar" table that fills in as you pluck each open string.
- **Equaliser:** handles you drag on the response curve, the selected band's poles and zeros, and a button that
  measures the audio thread with white noise.
- **Pedalboard:** the EQ, echo and reverb rendered in Python, with a live microphone mode for the EQ and echo, and a
  "record a clap" room.
- **Pitch correction:** works on the synthetic singer or your own recording, with a live mode.

The design is panel steel with a smoked strobe window, and one enamel colour per effect, like a pedalboard. Fonts
are Michroma and Atkinson Hyperlegible.

## Bugs worth remembering

- **The sweep measurement read up to 40 dB wrong on a high-pass.** Its window started exactly at the deconvolved
  impulse, which cut off the band-limited pulse's pre-ringing. Starting 50 ms earlier fixed it. Harmonic distortion
  arrives about 300 ms early, so it stays out.
- **The phase vocoder wasn't the identity at ratio 1.** The synthesis phases started at zero. A peak with no
  predecessor (the first frame, or after silence) now keeps its analysis phase. The DC and Nyquist bins were also
  being dropped.
- **Correction flipped between E and F** on a note sung near the midpoint. Hysteresis fixed it.
- **In the browser, the measurement passes coefficients through `processorOptions`, not the port.** With an
  `OfflineAudioContext`, a port message can arrive after rendering has started.
