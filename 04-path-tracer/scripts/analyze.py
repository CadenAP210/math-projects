"""Produce every figure and number in the README: python scripts/analyze.py [--quick]

1. Variance against N for five estimators of the same Cornell box: slope -1 for all, with
   different constants. MSE is measured against a 4096-sample reference.
2. Noisy and converged Cornell box renders.
3. White furnace: radiance returned by objects that absorb nothing, lit by radiance 1.
4. BVH: rays per second against a 20,480-triangle mesh, brute force vs NumPy BVH vs Numba BVH.
5. Stretch goal: glass and mirror spheres, and the same scene through a thin lens.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tracer.bvh import BVH  # noqa: E402
from tracer.camera import Camera  # noqa: E402
from tracer.geometry import intersect_triangles  # noqa: E402
from tracer.image import to_bytes  # noqa: E402
from tracer.render import Options, render, trace  # noqa: E402
from tracer.scenes import cornell, depth_of_field, furnace  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results"
QUICK = "--quick" in sys.argv
INK = "#1d1b18"
STRATEGIES = {
    "uniform hemisphere": Options(sampling="uniform", nee=False, mis=False),
    "cosine-weighted": Options(sampling="cosine", nee=False, mis=False),
    "cosine + light sampling": Options(sampling="cosine", nee=True, mis=False),
    "cosine + light sampling, MIS": Options(sampling="cosine", nee=True, mis=True),
}
COLOURS = ["#9a8f80", "#c2662d", "#4f7a8c", "#1d1b18"]


def save_png(path: Path, radiance, exposure=1.0):
    plt.imsave(path, to_bytes(radiance, exposure))


def variance_study(metrics):
    """MSE of the N-sample image against a reference, for N = 1 .. 256, plus each estimator's constant.

    E[MSE] = sigma^2 / N + sigma_ref^2 / N_ref, so the reference's own noise is subtracted using its
    measured per-pixel variance. The constant sigma^2 is the per-sample variance over a long run: the
    paths that find the light are rare and very bright, so short runs underestimate it.
    """
    size, ref_spp, long_spp = (32, 512, 128) if QUICK else (64, 4096, 1024)
    scene, cam = cornell()
    t = time.time()
    ref = render(scene, cam, size, size, ref_spp, np.random.default_rng(100))
    reference, floor = ref.mean(), float(ref.variance().mean()) / ref_spp
    print(f"reference {ref_spp} spp in {time.time() - t:.0f} s")
    ns = 2 ** np.arange(0, 9)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
    result = {}
    for (name, opts), colour in zip(STRATEGIES.items(), COLOURS):
        mse = []
        for k, n in enumerate(ns):
            img = render(scene, cam, size, size, int(n), np.random.default_rng(1000 + k), opts).mean()
            mse.append(float(np.mean((img - reference) ** 2)) - floor)
        slope = np.polyfit(np.log(ns), np.log(np.maximum(mse, 1e-12)), 1)[0]
        sigma2 = float(render(scene, cam, size, size, long_spp, np.random.default_rng(7), opts).variance().mean())
        result[name] = {"slope": round(float(slope), 3), "per_sample_variance": round(sigma2, 5), "mse": mse}
        ax.loglog(ns, mse, "o", color=colour, ms=4.5)
        ax.loglog(ns, sigma2 / ns, color=colour, lw=1.4, label=f"{name}  (fit slope {slope:.2f})")
    ax.set_xlabel("samples per pixel, N")
    ax.set_ylabel("mean squared error of the image")
    ax.set_title("Dots: measured error. Lines: per-sample variance / N.", loc="left", fontsize=9.5)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    base = result["uniform hemisphere"]["per_sample_variance"]
    for r in result.values():
        r["variance_vs_uniform"] = round(r["per_sample_variance"] / base, 4)
    metrics["variance"] = result

    # The same estimators in a box lit by its whole ceiling, where light sampling alone falls apart.
    panel, _ = cornell("panel")
    names = ["cosine-weighted", "cosine + light sampling", "cosine + light sampling, MIS"]
    both = {}
    for label, sc in (("small light", scene), ("whole-ceiling light", panel)):
        both[label] = {n: float(render(sc, cam, size, size, long_spp // 2, np.random.default_rng(8),
                                       STRATEGIES[n]).variance().mean()) for n in names}
    x = np.arange(len(names))
    for j, (label, vals) in enumerate(both.items()):
        bx.bar(x + (j - 0.5) * 0.38, [vals[n] for n in names], 0.36, color=["#c2662d", "#4f7a8c"][j], label=label)
    bx.set_yscale("log")
    bx.set_xticks(x, ["BSDF only", "light only", "MIS"])
    bx.set_ylabel("per-sample variance")
    bx.set_title("MIS is never the worst, whatever the light", loc="left", fontsize=9.5)
    bx.legend(frameon=False, fontsize=8)
    for a in (ax, bx):
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "variance.png", dpi=160)
    plt.close(fig)
    metrics["mis"] = {k: {n: round(v, 5) for n, v in vals.items()} for k, vals in both.items()}
    print("variance", {k: (v["slope"], v["variance_vs_uniform"]) for k, v in result.items()})
    print("mis", metrics["mis"])


def cornell_renders(metrics):
    size = 96 if QUICK else 256
    scene, cam = cornell()
    noisy = render(scene, cam, size, size, 4, np.random.default_rng(1))
    save_png(OUT / "cornell_4spp.png", noisy.mean())
    spp = 64 if QUICK else 1024
    t = time.time()
    clean = render(scene, cam, size, size, spp, np.random.default_rng(2))
    metrics["cornell"] = {"size": size, "spp": spp, "seconds": round(time.time() - t, 1),
                          "mean_rgb": [round(float(x), 4) for x in clean.mean().mean(axis=(0, 1))]}
    save_png(OUT / "cornell.png", clean.mean())
    print("cornell", metrics["cornell"])


def furnace_test(metrics):
    out = {}
    for kind in ("diffuse", "glass", "mirror"):
        scene, cam = furnace(kind)
        rng = np.random.default_rng(3)
        o, d = cam.rays(160, 120, rng)
        r = trace(scene, o, d, rng, Options(roulette=False, max_depth=256))
        out[kind] = {"max_error": float(np.abs(r - 1).max())}
    scene, cam = furnace("diffuse")
    acc = render(scene, cam, 160, 120, 16 if QUICK else 64, np.random.default_rng(4))
    out["diffuse_with_roulette_mean"] = round(float(acc.mean().mean()), 5)
    # Two that are wrong on purpose, on one sphere in the furnace (every path bounces once, then escapes):
    # leave the cosine out of the weight, or forget to divide by the pdf.
    from tracer import render as R
    from tracer.scene import Material, Scene

    lone = Scene(materials={"m": Material((1.0, 1.0, 1.0))}, environment=(1.0, 1.0, 1.0))
    lone.sphere((0, 0, 0), 1.0, "m")
    lone.build()
    view = Camera(position=(0, 0, -4), look_at=(0, 0, 0), vfov=25)
    original = R.uniform_hemisphere
    broken = {
        "missing_cosine": lambda local, pdf: pdf * local[:, 2],  # f cos / pdf becomes f / pdf
        "missing_pdf": lambda local, pdf: np.ones_like(pdf),  # f cos / pdf becomes f cos
    }
    for name, wrong in broken.items():
        R.uniform_hemisphere = lambda u1, u2, wrong=wrong: (lambda lp: (lp[0], wrong(*lp)))(original(u1, u2))
        try:
            o, d = view.rays(64, 64, np.random.default_rng(5))
            r = trace(lone, o, d, np.random.default_rng(5), Options(sampling="uniform", nee=False))
            out[name] = round(float(r[np.abs(r - 1).max(axis=1) > 0].mean()), 4)  # pixels on the sphere
        finally:
            R.uniform_hemisphere = original
    metrics["furnace"] = out
    print("furnace", out)


def rock(subdivisions=5, seed=0):
    """An icosphere, roughened: 20 * 4^5 = 20,480 triangles."""
    t = (1 + 5**0.5) / 2
    v = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    verts = [np.array(p, float) / np.linalg.norm(p) for p in v]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
             (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
             (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(subdivisions):
        cache, new = {}, []

        def mid(a, b):
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = verts[a] + verts[b]
                verts.append(m / np.linalg.norm(m))
                cache[key] = len(verts) - 1
            return cache[key]

        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new
    p = np.array(verts)
    rng = np.random.default_rng(seed)
    bumps = sum(rng.normal(scale=0.08 / (k + 1)) * np.sin(p @ rng.normal(size=3) * (2 + 3 * k)) for k in range(6))
    p = p * (1 + bumps)[:, None]
    f = np.array(faces)
    return p[f[:, 0]], p[f[:, 1]], p[f[:, 2]]


def bvh_benchmark(metrics):
    v0, v1, v2 = rock()
    t = time.time()
    bvh = BVH(v0, v1, v2)
    build = time.time() - t
    cam = Camera(position=(0, 0.4, -3.2), look_at=(0, 0, 0), vfov=40)
    o, d = cam.rays(128, 128, np.random.default_rng(0))
    bvh.intersect(o[:64], d[:64], backend="numba")  # compile
    timings = {}
    for name, fn in {
        "brute force (NumPy)": lambda: intersect_triangles(o, d, v0, v1 - v0, v2 - v0),
        "BVH, NumPy traversal": lambda: bvh.intersect(o, d, backend="numpy"),
        "BVH, Numba traversal": lambda: bvh.intersect(o, d, backend="numba"),
    }.items():
        t = time.time()
        res = fn()
        timings[name] = time.time() - t
        if name.startswith("brute"):
            reference = res
        else:
            assert np.allclose(np.nan_to_num(res[0], posinf=0), np.nan_to_num(reference[0], posinf=0))
    rays = len(o)
    metrics["bvh"] = {"triangles": len(v0), "nodes": len(bvh.lo), "build_seconds": round(build, 2), "rays": rays,
                      "rays_per_second": {k: round(rays / v) for k, v in timings.items()},
                      "speedup_vs_brute": {k: round(timings["brute force (NumPy)"] / v, 1) for k, v in timings.items()}}
    print("bvh", metrics["bvh"])
    # A depth image of the rock, shaded by normal, to show what was intersected.
    t_hit, tri, *_ = bvh.intersect(*cam.rays(256, 256, None, jitter=False), backend="numba")
    n = np.cross(v1 - v0, v2 - v0)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    img = np.where((tri >= 0)[:, None], 0.5 + 0.5 * n[np.maximum(tri, 0)], 0.96)
    plt.imsave(OUT / "rock_normals.png", np.clip(img.reshape(256, 256, 3), 0, 1))


def stretch_renders(metrics):
    size = 96 if QUICK else 256
    spp = 64 if QUICK else 768
    out = {}
    for name, (scene, cam) in {"glass": cornell("glass"), "focus": depth_of_field(focus="near"),
                               "panel": cornell("panel")}.items():
        t = time.time()
        acc = render(scene, cam, size, size, spp, np.random.default_rng(6))
        save_png(OUT / f"{name}.png", acc.mean())
        out[name] = {"spp": spp, "seconds": round(time.time() - t, 1)}
    metrics["stretch"] = out
    print("stretch", out)


def main():
    OUT.mkdir(exist_ok=True)
    metrics = {}
    furnace_test(metrics)
    variance_study(metrics)
    bvh_benchmark(metrics)
    cornell_renders(metrics)
    stretch_renders(metrics)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
