# Persistent homology

This project computes persistent homology from scratch in Python and NumPy, then uses it to find loops in noisy
samples, in handwritten digits and in a chaotic attractor. The stretch goal covers both options in the brief: the
clearing optimization (together with the persistent cohomology that makes it pay off) and the Mapper algorithm.
The web page runs all of it in the browser through Pyodide.

![Points, spreading drops and the barcode](results/filtration.png)

What's built:

- **Vietoris–Rips filtrations** (`topo/complex.py`) up to tetrahedra, with a radius cap.
- **Triangulations with known homology:** circle, octahedral sphere, torus, Klein bottle and the 6-vertex projective
  plane.
- **Boundary matrices over ℤ/2 and Betti numbers** (`topo/homology.py`), by Gaussian elimination.
- **The standard persistence algorithm** (column reduction), with clearing, a cohomology variant, and a
  representative cycle for every bar.
- **Independent checks** (`topo/reference.py`): persistent Betti numbers computed from plain ranks, and H₀ from
  Kruskal's minimum spanning tree.
- **Bottleneck distance** (`topo/bottleneck.py`), by binary search over candidate costs with a bipartite-matching
  test.
- **Mapper** (`topo/mapper.py`) with single-linkage clustering.
- **Data** (`topo/data.py`): noisy shapes, farthest-point landmarks, delay embeddings, the Lorenz system (RK4) and
  MNIST. The MNIST files are the copy project 01 downloaded.

## Running it

```
pip install numpy pytest matplotlib
python -m pytest                    # 59 tests, about 7 s
python scripts/analyze.py           # every number below, plus results/*.png (about 10 minutes)
python serve.py                     # from the repo root, then open /08-persistent-homology/web/
```

Ripser and GUDHI aren't installed here, and installing packages is blocked in this environment. So instead of
comparing against them, every barcode is checked against two methods that share none of its pairing logic (below).

## Homology over ℤ/2

A simplicial complex has a boundary map ∂ₖ that sends each k-simplex to the sum of its (k−1)-faces. Working mod 2,
signs don't matter, and ∂ₖ₋₁∂ₖ = 0 because each (k−2)-face is counted twice. The Betti numbers are

  βₖ = dim ker ∂ₖ − dim im ∂ₖ₊₁ = nₖ − rank ∂ₖ − rank ∂ₖ₊₁.

Columns are stored as Python integers used as bit-sets, so adding two columns is one XOR, which runs in C over
64-bit words. The lowest one of a column is `bit_length() − 1`.

| Space | Simplices (n₀, n₁, n₂) | β, computed | Expected |
|---|---|---|---|
| Circle, 7 edges | 7, 7 | 1, 1 | 1, 1 |
| Sphere (octahedron) | 6, 12, 8 | 1, 0, 1 | 1, 0, 1 |
| Torus (3×3 grid) | 9, 27, 18 | 1, 2, 1 | 1, 2, 1 |
| Klein bottle (4×4 grid) | 16, 48, 32 | 1, 2, 1 | 1, 2, 1 |
| Projective plane (6 vertices) | 6, 15, 10 | 1, 1, 1 | 1, 1, 1 |

The Klein bottle and the projective plane are the interesting rows. Over ℤ/2 they have a 2-cycle and the extra loop.
Over the rationals both disappear, because they can't be oriented. Arithmetic mod 2 doesn't see orientation. The
tests also check the Euler characteristic, Σ(−1)ᵏnₖ = Σ(−1)ᵏβₖ, and that ∂∂ = 0 on random Rips complexes.

## Persistence

A filtration orders the simplices so that each face comes before its cofaces. A Rips simplex enters at its longest
edge, and ties break by dimension. Reduce the boundary matrix from left to right, adding earlier columns whenever two
share a lowest one. If column j ends with lowest one i, simplex i created a class and simplex j killed it, giving the
bar [value(i), value(j)). A simplex whose column reduces to zero and that is never anyone's lowest one starts a class
that never dies.

The reduced column of j is a sum of boundaries, so it is a cycle. Its latest simplex is i, so it already exists at
birth. It is therefore a representative of the class for the bar's whole life. For an H₁ bar it is a loop of edges
around the hole, which is how the page outlines holes.

**Checks.** The persistent Betti number β_k^{a,b} counts classes born by step a that are still alive at step b. It
equals dim Z_k(K_a) − dim(Z_k(K_a) ∩ B_k(K_b)). `reference.py` computes it from plain ranks, using
dim(U ∩ V) = dim U + dim V − dim(U + V). A barcode is right exactly when, for every pair a ≤ b, the number of bars
covering [a, b] equals β_k^{a,b}. The checks cover:

- 25 random Rips filtrations up to tetrahedra, checked in H₀, H₁ and H₂ at every pair of filtration values;
- 50 random point clouds whose H₀ deaths equal the minimum-spanning-tree edge lengths from Kruskal's algorithm.

## Signal and noise

Twenty noisy samples per noise level, from a unit circle (100 points) and a figure eight of two unit circles (160
points). A loop counts as found when the right number of H₁ bars are at least twice as long as the next one.

| σ | Circle found | Figure eight found | Bottleneck distance, figure eight (mean) | Stability bound max\|ΔD\| |
|---|---|---|---|---|
| 0.05 | 20/20 | 20/20 | 0.12 | 0.29 |
| 0.10 | 20/20 | 20/20 | 0.28 | 0.57 |
| 0.20 | 20/20 | 20/20 | 0.58 | 1.09 |
| 0.25 | 20/20 | 18/20 | 0.65 | 1.36 |
| 0.30 | 16/20 | 16/20 | 0.68 | 1.59 |
| 0.35 | 9/20 | 4/20 | 0.71 | 1.86 |
| 0.50 | 3/20 | 0/20 | 0.70 | 2.67 |

![Loops found and bottleneck distance against noise](results/noise.png)

**Stability.** Each Rips simplex enters at the length of its longest edge. So if no pairwise distance changes by
more than δ = max|D − D′|, no simplex's entry value moves by more than δ. The two filtrations are then δ-interleaved,
and the diagrams are within bottleneck distance δ (Chazal, de Silva, Oudot). Every sample measured obeys it. The
bound is loose by about a factor of 2, because noise moves some distances much more than it moves the features.

## Real data: loops in handwriting

Each inked pixel (intensity ≥ 128) of an MNIST test digit becomes a point, using a Rips complex capped at 6 pixels.
On the integer grid, a square of four pixels is a loop born at 1 and filled at √2. Grid artifacts therefore last at
most √2 − 1 ≈ 0.41, and a loop of a full pixel or more is ink. Here are 200 test digits per class, with no training:

| Digit | No loops | One | Two | Three or more |
|---|---|---|---|---|
| 0 | 3 | **188** | 8 | 1 |
| 1 | **200** | 0 | 0 | 0 |
| 2 | **117** | 66 | 15 | 2 |
| 3 | **136** | 57 | 6 | 1 |
| 4 | **147** | 48 | 3 | 2 |
| 5 | **121** | 64 | 11 | 4 |
| 6 | 17 | **173** | 9 | 1 |
| 7 | **181** | 19 | 0 | 0 |
| 8 | 1 | 29 | **166** | 4 |
| 9 | 4 | **189** | 5 | 2 |

The loops match how the digits are drawn. Every 1 is loop-free, 94% of 0s and 9s have one loop, and 83% of 8s have
two. The off-mode counts are real handwriting. A curled 2 or a closed-top 4 really does have a loop, and an 8 drawn
with an open top has only one.

## A chaotic attractor from one coordinate

The Lorenz system (σ = 10, ρ = 28, β = 8/3) is integrated by RK4 with dt = 0.01 for 200 time units, after a burn-in.
Persistence is computed on 250 farthest-point landmarks, with the Rips scale capped at 0.45 of the cloud's width.
Takens' theorem says the delay vectors (x(t), x(t+τ), x(t+2τ)) reconstruct the attractor's topology from x alone:

| Points | Longest H₁ bars ÷ cloud width |
|---|---|
| The attractor (x, y, z) | 0.111, 0.100, then 0.032 |
| Delay embedding of x, τ = 0.16 | 0.111, 0.095, then 0.047 |

Both show the two wings as two long bars. How well the reconstruction works depends on τ, as this sweep on 200
landmarks shows:

| τ (time units) | 0.04 | 0.08 | 0.12 | 0.16 | 0.24 | 0.32 | 0.48 |
|---|---|---|---|---|---|---|---|
| 2nd bar ÷ 3rd bar | 2.3 | 3.4 | 3.4 | 2.7 | 2.0 | 1.05 | 1.06 |

- **Too short a delay** squashes the cloud onto the diagonal, so the loops are thin.
- **Too long a delay** folds it over itself, and by τ = 0.32 the two loops are no longer distinguishable.
- **The sweet spot** is τ ≈ 0.08–0.12, where the second loop bar is 3.4 times the third.

## Stretch goal 1: clearing and cohomology

Clearing (Chen and Kerber, 2011) works like this: if column j has lowest one i, then column i reduces to zero, so it
can be skipped. That only helps if dimensions are reduced from the top down, and for H₁ of a Rips complex it barely
helps at all. The expensive columns are triangles, and only tetrahedra could clear them.

Reducing the coboundary matrix (de Silva, Morozov and Vejdemo-Johansson, 2011) gives the same pairs with the roles
swapped. It processes the simplices from last to first and takes each column's pivot at its earliest coface.
Clearing now runs upward:

- every edge that merges two components is skipped;
- the triangles are never reduced;
- an edge whose first coface isn't taken yet is an apparent pair, and its column is never built.

This is the idea behind Ripser. The benchmark samples a circle and builds every simplex up to length 0.8, in CPython:

| Points | Simplices | Homology | Homology + clearing | Cohomology + clearing |
|---|---|---|---|---|
| 200 | 76,874 | 0.14 s / 663,518 additions | 0.13 s / 633,192 | 0.05 s / 498 |
| 400 | 570,057 | 1.78 s / 5,926,210 | 1.79 s / 5,780,257 | 0.60 s / 1,751 |
| 800 | 4,390,344 | (not run) | 31.6 s / 56,607,597 | 9.8 s / 6,142 |

![Runtime against filtration size](results/runtime.png)

Cohomology cuts column additions by a factor of 9,000. In this Python implementation the time left over is mostly
building the complex and the boundary index, not reducing it. Profiling also brought two plain engineering wins:

- **Indexing bit-sets within one dimension** makes each column as long as the number of simplices one dimension
  down, not the whole filtration. That gave an 8× speedup.
- **Building faces by integer keys and `searchsorted`** replaced a dictionary lookup per face.

## Stretch goal 2: Mapper

The lens is a coordinate, cut into overlapping intervals. Each interval's points are clustered by single linkage at
scale ε, and clusters that share points are joined by an edge. The default ε is twice the longest
minimum-spanning-tree edge:

- the MST edge alone is the smallest scale that connects the whole cloud;
- slicing the cloud into bands removes some of the detours a chain needs;
- 1.5× gets 18 of 20 seeds right, and 2× gets all of them.

Results over 20 seeds:

- **Circle** (300 points, 8 bands): exactly one loop in the graph every time.
- **Figure eight** (400 points, 10 bands): exactly two loops every time, with the lens horizontal or vertical.
- **Lorenz attractor**, lens z: no loops with 8 bands, 1 with 10, and the correct 2 from 12 bands up. A band must be
  narrower than a wing for its loop to survive.

## The page

- **Spreading ink (hero).** Each point is a drop of ink of radius r/2, and the drops spread as you scrub r. Open
  loops are outlined by their representative cycles. The barcode alongside is clickable, and hovering a green bar
  picks out its loop. You can switch between five data sets, including points you place yourself, and show the edges
  and triangles of the Rips complex.
- **Counting holes.** The rank computation for each triangulated space, with its gluing diagram.
- **Signal and noise.** A noisy figure eight, its persistence diagram against the clean one, and the live bottleneck
  distance next to its bound.
- **Handwriting.** MNIST digits with their loops drawn on the pixels, and the full table.
- **Lorenz.** The attractor or its delay reconstruction, which you can turn by dragging, with a τ slider and the bar
  lengths.
- **Mapper.** The graph drawn over the data, with sliders for the number of bands and their overlap.

The colours are oak-gall ink on stone-grey paper. Verdigris marks loops, and cinnabar marks the current scale. The
fonts are Alegreya and Alegreya Sans.

## Bugs worth remembering

- **Mapper broke loops for two reasons.** Adjacent intervals shared no sample points (fixed by raising the overlap
  from 30% to 50%), and clusters split inside an interval (fixed by the 2× MST scale). Both cases are in the tests.
- **Clearing was expected to be the stretch goal's big win, and it saved 2%.** It only pays in cohomology.
- **Python XOR on whole-filtration bit-sets was the real bottleneck.** With 4 million simplices each column was 70 KB.
- **Tide data from project 19 was tried first as the real data set.** It gives no clean loop: the spring–neap cycle
  changes the amplitude and fills the hole in. MNIST has an answer known in advance, which makes it the better test.
- **The delay reconstruction looked like a shapeless star on the page.** It lies along the diagonal of the embedding.
  The default view now lays the diagonal across and stands the anti-diagonal up, so each wing shows as an ellipse.
