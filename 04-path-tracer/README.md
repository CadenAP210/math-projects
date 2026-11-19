# Monte Carlo path tracer

A path tracer written from scratch in Python with NumPy. It renders images by estimating the rendering equation

```
L_o(x, ω_o) = L_e(x, ω_o) + ∫ f_r(x, ω_i, ω_o) L_i(x, ω_i) cos θ_i dω_i
```

with Monte Carlo integration, and measures whether its variance reduction works. The hot loop, BVH traversal, is
also compiled with Numba. Every claim below is measured by `scripts/analyze.py` or checked by a test.

![The Cornell box at 4 and at 1,024 samples per pixel](results/cornell_4spp.png) ![](results/cornell.png)

## Results

| Check | Result |
|---|---|
| White furnace: diffuse, glass and mirror shapes that absorb nothing, under radiance 1 | **exactly 1** at every pixel without roulette; **0.99996** on average with it |
| The same furnace, broken on purpose | cosine left out: **2.0**; pdf not divided by: **0.157 = 1/2π**, as the algebra predicts |
| Direct light on a floor under a square light, against Lambert's closed-form form factor | all five estimators within **4 standard errors** (a test) |
| Error of the image against a 4,096-sample reference, N = 1 to 256 | fitted slopes **−0.98 to −1.04**: every estimator falls as 1/N |
| Per-sample variance, Cornell box, relative to uniform hemisphere sampling | cosine-weighted **0.68**; plus light sampling **0.11**; MIS **0.11** |
| Per-sample variance with the whole ceiling as the light | cosine 0.092, light sampling alone **0.93**, MIS **0.033**: MIS beats both of its parts |
| Rays against a 20,480-triangle mesh | brute force 1,143 rays/s; NumPy BVH **64,500** (56×); Numba BVH **2.9 million** (2,561×), identical hits |
| Russian roulette against paths cut only at depth 40 | means agree within 4 standard errors (a test) |

![Error against samples for four estimators, and MIS against its parts](results/variance.png)

## How it works

1. **Rays and geometry** (`tracer/geometry.py`). Spheres by the quadratic `t² + 2b′t + c′ = 0`, taking the near root
   if it is ahead of the ray and the far one if the ray starts inside. Planes by `t = (k − n·o)/(n·d)`. Triangles by
   Möller–Trumbore, which solves `o + t d = v₀ + u e₁ + v e₂` by Cramer's rule. The tests aim rays at known
   barycentric points and get them back.
2. **The path tracer** (`tracer/render.py`). It runs wavefront style: every path advances one bounce at a time as
   NumPy arrays, and finished paths drop out. Each path carries a throughput, the product of `f_r cos θ / pdf` so
   far, which multiplies any light it meets. **Russian roulette** starts at the third bounce: continue with
   probability `q` (the throughput's largest channel, at most 0.95) and divide by `q`. It stays unbiased because
   `E = q·(X/q) + (1 − q)·0 = X`. Long paths cost less, and the variance rises a little.
3. **Importance sampling** (`tracer/sampling.py`).
   - Uniform hemisphere sampling has `pdf = 1/2π`.
   - Cosine-weighted sampling has `pdf = cos θ/π`, which cancels the cosine. For a diffuse surface
     `f_r cos/pdf = albedo`, a constant.
4. **Next-event estimation and MIS.** At each diffuse bounce, a point on a light is also sampled by area and tested
   with a shadow ray. Its area pdf becomes a solid-angle pdf through `pdf_ω = pdf_A · r² / cos θ_light`; the tests
   check this against the closed-form solid angle of a triangle. The light sample and the BSDF sample are combined
   with the power heuristic `w = p_a² / (p_a² + p_b²)`. So when a BSDF-sampled path hits a light, it counts only by
   its share, and every path is counted exactly once.
5. **A BVH** (`tracer/bvh.py`). It is built top-down with the binned surface area heuristic: 12 candidate planes per
   axis, each scored as `1 + Σ area(child)/area(parent) · triangles(child)` against the cost of a leaf. The tree is
   stored flat and traversed two ways:
   - in NumPy, a bundle of rays per node;
   - in Numba (`tracer/fast.py`), one ray at a time with a small stack, nearer child first, in parallel over rays.

   Scenes choose automatically: Numba where it is installed, else brute force for under 256 triangles (one NumPy
   call beats walking a tree node by node from Python), else the NumPy BVH.

## Stretch goal: glass and depth of field

- **Glass.** A smooth dielectric with the exact unpolarised Fresnel reflectance. Each path reflects with probability
  `F` and otherwise refracts by Snell's law, `sin θ_t = sin θ_i / η`. Past the critical angle it always reflects.
  Choosing by `F` instead of weighting by it samples the delta BSDF exactly, so the glass furnace returns 1 at every
  pixel. The tests check Snell's law both ways through a slab (the ray leaves parallel to how it entered), total
  internal reflection at 50°, and the 4% reflection at normal incidence.
- **Depth of field.** A thin-lens camera. Each ray leaves a random point on the lens disc and aims at the point where
  the pinhole ray crosses the plane of focus. The tests confirm that rays through different lens points meet on that
  plane and spread apart off it. On the web page you click the picture to focus.

![Glass and mirror spheres, and the same scene through a lens](results/glass.png) ![](results/focus.png)

## Two bugs worth recording

- **Shadow rays blocked by their own light.** A shadow ray starts a small offset off the surface. Its length limit
  was still measured from the surface point, minus a relative 10⁻⁴ margin. In a 100 m scene that offset is 1 mm,
  larger than the margin, so the ray reached the light and counted it as a blocker. Direct light came out as 0. The
  fix measures the shadow ray from its real start and stops it one offset short of the light. The closed-form Lambert
  test caught it; the Cornell box, at a smaller scale, didn't.
- **A misleading variance plot.** In the first short runs, cosine sampling looked worse than uniform. The paths that
  find a small light are rare and very bright, so a few hundred samples underestimate the variance, uniform's most of
  all. Measured properly over 1,024 samples, cosine is 0.68 of uniform. The analysis now:
  - takes each estimator's constant from a long run's per-sample variance;
  - subtracts the reference image's own noise from the measured error.

## Known limitations

- Only diffuse, mirror and smooth glass materials. There are no glossy microfacet BSDFs, which is where MIS gains
  the most; the whole-ceiling light shows its value without them.
- RGB, not spectral, so glass has no dispersion.
- Only triangles emit light. Emissive spheres would need their own sampling routine.
- The browser has no Numba, so the page renders at 64–128 px with brute-force intersection, a few passes a second.

## Run it

```bash
pip install numpy matplotlib pytest numba   # numba is optional; it makes renders about 4× faster
python -m pytest -q                         # 55 tests, a few seconds
python scripts/analyze.py                   # every figure and number above, about 10 minutes
python scripts/analyze.py --quick           # the same at low resolution, about 30 s
```

The web page runs the same Python in Pyodide. Serve the repository root (`python -m http.server 8765`) and open
`http://127.0.0.1:8765/04-path-tracer/web/`.

## Layout

| File | What it holds |
|---|---|
| `tracer/geometry.py` | Ray–sphere, ray–plane, Möller–Trumbore ray–triangle, vectorised |
| `tracer/bvh.py` | Binned-SAH BVH build and NumPy traversal |
| `tracer/fast.py` | Numba traversal: nearest hit and shadow rays |
| `tracer/sampling.py` | Hemisphere samplers, orthonormal basis, light sampling, power heuristic, Fresnel |
| `tracer/scene.py` | Materials, scene building, intersection across triangles, spheres and planes |
| `tracer/camera.py` | Pinhole and thin-lens camera |
| `tracer/render.py` | The path tracer, next-event estimation, glass, and the running mean and variance |
| `tracer/scenes.py` | Cornell box (classic, whole-ceiling light, glass), depth of field, white furnace, Lambert check |
| `tracer/image.py` | Tonemapping and sRGB encoding |
| `scripts/analyze.py` | Every figure and number in this README |
| `web/` | The browser page and its Python bridge |

References: Pharr, Jakob and Humphreys, *Physically Based Rendering*, 4th ed.; Veach, *Robust Monte Carlo Methods
for Light Transport Simulation* (1997), chapter 9 for MIS; Möller and Trumbore (1997); Duff et al., *Building an
Orthonormal Basis, Revisited* (2017).
