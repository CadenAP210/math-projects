"""Echo, convolution reverb, and the image-source room."""

import numpy as np
import pytest

from tunefx import effects as E
from tunefx import filters as F

RATE = 48000


def test_echo_matches_per_sample_loop():
    x = np.random.default_rng(1).standard_normal(20000)
    for delay, g in ((0.005, 0.7), (0.05, -0.4)):
        y = E.echo(x, RATE, delay=delay, feedback=g, damping=2500, mix=1.0)
        assert np.allclose(y, E.echo_loop(x, RATE, delay, g, damping=2500), atol=1e-12)


def test_echo_tail_and_decay():
    x = np.zeros(4800)
    x[0] = 1.0
    y = E.echo(x, RATE, delay=0.01, feedback=0.5, damping=20000, mix=1.0, tail=0.05)
    D = 480
    # The loop's low-pass spreads each repeat out but keeps its area (unity gain at DC), so compare areas.
    peaks = [np.sum(y[k * D - 5: k * D + 200]) for k in (1, 2, 3)]
    assert peaks[0] == pytest.approx(0.5, rel=0.01)
    assert peaks[1] / peaks[0] == pytest.approx(0.5, rel=0.05) and peaks[2] / peaks[1] == pytest.approx(0.5, rel=0.05)
    with pytest.raises(ValueError):
        E.echo(x, RATE, feedback=1.0)


def test_echo_poles_inside_circle():
    p = E.echo_poles(64, 0.8, 3000, RATE)
    assert len(p) == 65 and np.max(np.abs(p)) < 1
    p0 = E.echo_poles(64, 0.8, RATE * 0.49, RATE)  # nearly no damping: radius → g^(1/D)
    assert np.max(np.abs(p0)) == pytest.approx(0.8 ** (1 / 64), abs=2e-3)


@pytest.mark.parametrize("nx,nh,block", [(10000, 3001, 1024), (777, 5000, 256), (1, 10, 4096)])
def test_overlap_add_is_linear_convolution(nx, nh, block):
    rng = np.random.default_rng(nx)
    x, h = rng.standard_normal(nx), rng.standard_normal(nh)
    assert np.allclose(E.ola_convolve(x, h, block), np.convolve(x, h), atol=1e-10)


@pytest.mark.parametrize("nh,block", [(1000, 128), (128, 128), (5, 64), (4097, 256)])
def test_partitioned_convolution_streams_exactly(nh, block):
    rng = np.random.default_rng(nh)
    x, h = rng.standard_normal(3000), rng.standard_normal(nh)
    out = E.PartitionedConvolver(h, block).run(x)
    ref = np.convolve(x, h)
    assert np.allclose(out[: len(ref)], ref, atol=1e-10)
    assert np.allclose(out[len(ref):], 0, atol=1e-10)


def test_partitioned_convolution_is_real_time_capable():
    import time

    ir = E.room_ir(RATE, rt60=1.5)
    pc = E.PartitionedConvolver(ir, 256)
    z = np.zeros(256)
    t = time.perf_counter()
    for _ in range(50):
        pc.process(z)
    per_block = (time.perf_counter() - t) / 50
    assert per_block < 256 / RATE  # each block finishes before the next one is due


def test_room_ir_direct_path_and_decay():
    size, src, lis = (6.0, 4.0, 3.0), (1.0, 1.0, 1.5), (4.0, 3.0, 1.5)
    h = E.room_ir(RATE, size, src, lis, rt60=0.8)
    d = np.linalg.norm(np.subtract(src, lis))
    first = np.argmax(np.abs(h) > 0.05 * np.max(np.abs(h)))
    assert abs(first / RATE - d / 343.0) < 2 / RATE
    assert E.rt60_from_ir(h, RATE) == pytest.approx(0.8, rel=0.2)


def test_trim_ir_and_reverb():
    rng = np.random.default_rng(0)
    clap = np.concatenate((0.001 * rng.standard_normal(4800), rng.standard_normal(RATE) * np.exp(-np.arange(RATE) / 4000)))
    h = E.trim_ir(clap, RATE)
    assert np.max(np.abs(h)) == pytest.approx(1.0) and len(h) < len(clap) and abs(h[-1]) < 1e-6
    x = np.random.default_rng(1).standard_normal(4000)
    y = E.reverb(x, h, mix=0.0)
    assert np.allclose(y[: len(x)], x) and len(y) == len(x) + len(h) - 1


def test_equalizer_flat_when_gains_are_zero():
    x = np.random.default_rng(2).standard_normal(5000)
    assert np.allclose(E.equalize(x, E.DEFAULT_EQ, RATE), x, atol=1e-12)
    bands = [dict(b, gain=6.0) for b in E.DEFAULT_EQ]
    h = F.cascade_freqz(E.eq_sections(bands, RATE), [1500.0], RATE)
    assert F.db(h)[0] > 6.0
