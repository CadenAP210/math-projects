"""Live from the microphone with sounddevice: a terminal tuner, and live pitch correction.

    python -m tunefx.live tuner                 # pluck a string; Ctrl-C to stop
    python -m tunefx.live tuner --method fft    # watch the FFT-peak method jump octaves on a low E
    python -m tunefx.live correct --key A --scale minor   # sing; use headphones to avoid feedback

Audio arrives in blocks from a callback on the audio thread; the callback only copies samples into a queue (or,
for correction, runs one hop of the vocoder), and the display runs on the main thread.
"""

from __future__ import annotations

import argparse
import queue
import sys

import numpy as np

from .pitch import Tuner
from .vocoder import StreamingCorrector


def _meter(c: float, width: int = 41) -> str:
    pos = int(round((np.clip(c, -50, 50) + 50) / 100 * (width - 1)))
    bar = ["·"] * width
    bar[width // 2] = "|"
    bar[pos] = "●"
    return "".join(bar)


def run_tuner(method: str, rate: int, block: int):
    import sounddevice as sd

    blocks: queue.Queue = queue.Queue()
    tuner = Tuner(rate, frame=2048 if rate <= 48000 else 4096, method=method)

    def callback(indata, frames, time, status):  # audio thread: copy and get out
        blocks.put(indata[:, 0].copy())

    print(f"Listening at {rate} Hz with {method}. Ctrl-C to stop.")
    with sd.InputStream(channels=1, samplerate=rate, blocksize=block, callback=callback):
        while True:
            reading = tuner.push(blocks.get())
            if reading is None:
                line = "  (quiet)"
            else:
                c = reading["cents"]
                mark = "in tune" if abs(c) < 3 else ("flat" if c < 0 else "sharp")
                line = f"{reading['name']:>4}  {reading['freq']:8.2f} Hz  {c:+6.1f} ¢  {_meter(c)}  {mark}"
            sys.stdout.write("\r" + line.ljust(90))
            sys.stdout.flush()


def run_correct(key: str, scale: str, strength: float, retune: float, rate: int):
    import sounddevice as sd

    corr = StreamingCorrector(rate, key, scale, strength, retune / 1000.0)
    hop = corr.hop

    def callback(indata, outdata, frames, time, status):
        outdata[:, 0] = corr.push(indata[:, 0])

    print(f"Correcting to {key} {scale}; latency {corr.n / rate * 1000:.0f} ms. Headphones on. Ctrl-C to stop.")
    with sd.Stream(channels=1, samplerate=rate, blocksize=hop, callback=callback):
        while True:
            sd.sleep(100)
            f0 = corr.last["f0"]
            text = "  —" if f0 is None else f"{f0:7.1f} Hz  shifting {corr.last['cents']:+6.1f} ¢"
            sys.stdout.write("\r" + text.ljust(60))
            sys.stdout.flush()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("tuner")
    t.add_argument("--method", default="yin", choices=["yin", "autocorrelation", "fft"])
    t.add_argument("--rate", type=int, default=48000)
    t.add_argument("--block", type=int, default=512)
    c = sub.add_parser("correct")
    c.add_argument("--key", default="C")
    c.add_argument("--scale", default="major", choices=["chromatic", "major", "minor", "pentatonic"])
    c.add_argument("--strength", type=float, default=1.0)
    c.add_argument("--retune", type=float, default=20.0, help="milliseconds")
    c.add_argument("--rate", type=int, default=48000)
    args = ap.parse_args(argv)
    try:
        if args.mode == "tuner":
            run_tuner(args.method, args.rate, args.block)
        else:
            run_correct(args.key, args.scale, args.strength, args.retune, args.rate)
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
