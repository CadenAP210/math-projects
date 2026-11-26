# Delaunay and Voronoi geometry library

A 2D computational geometry library in pure Python and NumPy:

- orientation and in-circle predicates that are always right, using a floating-point filter with an exact
  integer fallback, and a record of what goes wrong without them;
- Andrew's monotone chain convex hull;
- incremental Bowyer–Watson Delaunay triangulation, checked for the empty-circle property on 10,000 random and
  degenerate inputs and against SciPy (Qhull) up to 100,000 points;
- Voronoi diagrams as the dual, clipped to any convex region;
- Lawson edge flips, as a second route to the same triangulation;
- both application options from the brief: a terrain mesh of Mount St. Helens built by greedy insertion, and
  blue-noise sampling with Lloyd's method;
- the stretch goal: constrained Delaunay triangulation of polygons with holes.

Open the demo by serving the repository root (`python3 serve.py`) and going to
<http://127.0.0.1:8765/13-delaunay-voronoi/web/>. Everything on the page is computed by this package, running in
the browser with Pyodide.

```
geom/
  predicates.py  orient and incircle: float, exact, and filtered; Kettner's orientation grid
  hull.py        Andrew's monotone chain
  delaunay.py    Bowyer–Watson with ghost triangles, walking point location, BRIO/Hilbert insertion order,
                 constrained segments, inside/outside labelling; a vectorized empty-circle checker
  voronoi.py     circumcentres, Voronoi edges and rays, cells clipped to a convex region, cell colouring
  flips.py       a sweep triangulation and Lawson's flip algorithm
  sampling.py    white noise, jittered grid, Poisson-disk dart throwing, Lloyd relaxation, spectra
  terrain.py     the elevation grid, greedy insertion (Garland–Heckbert), regular-grid meshes, hillshade
scripts/prepare_data.py   downloads elevation tiles and builds data/terrain.npz (sources in data/ATTRIBUTION.md)
scripts/analyze.py        every number below; writes results/ and data/web/metrics.json
tests/                    61 tests
web/                      the page and its Python bridge
```

`python3 -m pytest -q tests` runs the tests in about 10 seconds. `python3 scripts/analyze.py` reproduces every
table in a few minutes (`--quick` for a fast check of the script).

## Predicates

Every decision in the library reduces to two signs. Orientation asks whether c is left of, right of, or on the
line through a and b:

    orient(a, b, c) = sign | bx − ax   by − ay |
                           | cx − ax   cy − ay |

The in-circle test asks whether d is inside the circle through a, b, c. Lifting each point onto the paraboloid
z = x² + y² turns that into an orientation test one dimension up: d is inside exactly when its lifted copy lies
below the plane through the lifted a, b, c.

    incircle(a, b, c, d) = sign | ax − dx   ay − dy   (ax − dx)² + (ay − dy)² |
                                | bx − dx   by − dy   (bx − dx)² + (by − dy)² |
                                | cx − dx   cy − dy   (cx − dx)² + (cy − dy)² |

### What floating point gets wrong

Kettner and colleagues' "Classroom examples of robustness problems" evaluates orient(p, q, r) for q = (12, 12),
r = (24, 24) and a 256 × 256 grid of points p, each one ulp apart, starting at (0.5, 0.5). The exact answer splits
the grid along its diagonal. In floating point:

| | Count of 65,536 |
|---|---:|
| Wrong sign | 11,972 |
| Opposite sign (left reported as right, or the reverse) | 672 |
| Reported collinear when it isn't | 11,300 |

![Kettner's grid, float and exact](results/predicates.png)

A triangulation built on these signs breaks in ways that depend on the input. Each row below is 200 inputs built
to sit on the edge: points within a few ulps of a line, points on a circle rounded to floats, and an integer grid
nudged by one ulp.

| Input | Arithmetic | Crashed | Overlapping triangles | Not Delaunay | Correct |
|---|---|---:|---:|---:|---:|
| Near a line | float | 8 | 89 | 77 | 26 |
| | exact | 0 | 0 | 0 | 200 |
| Rounded circle | float | 0 | 0 | 200 | 0 |
| | exact | 0 | 0 | 0 | 200 |
| Nudged grid | float | 0 | 0 | 185 | 15 |
| | exact | 0 | 0 | 0 | 200 |

The hull fares no better. On 200 near-collinear inputs the float version left points outside the hull every time
and returned a polygon that wasn't convex 74 times. The exact one was right every time.

### The fix

The filter computes the determinant in floating point together with Shewchuk's bound on its rounding error,
(3 + 16ε)ε times the sum of the absolute products for orientation and (10 + 96ε)ε times the permanent for
in-circle, with ε = 2⁻⁵³. If the determinant is larger than the bound, its sign is right. Otherwise the function
recomputes it exactly. Every float is a dyadic rational, so scaling all the coordinates by one common power of
two makes them integers, and Python's integers are exact at any size.

Timing in-circle on random input (CPython, per call):

| Float only | Filtered | Exact only |
|---:|---:|---:|
| 295 ns | 379 ns | 2,689 ns |

On random points the fallback never ran in 20,000 calls, so the filter costs about 30% over a bare float test. My
first exact version used `fractions.Fraction` and was much slower; scaling to integers made the 10,000-input property
test four times faster.

## Bowyer–Watson

Points go in one at a time. Each new point finds the triangle containing it by walking across the mesh from the
last triangle created, testing which edge to cross with orient. Every triangle whose circumcircle contains the new
point is removed (the cavity, found by breadth-first search from the containing triangle), and the cavity's
boundary is joined to the new point. Delaunay's empty-circle property says the circumcircle of each triangle
contains no other point; the cavity is exactly the set of triangles that the new point would violate.

Two choices make this fast and simple:

- Ghost triangles. Each hull edge u→v has a triangle (u, v, ∞) on its outside. Its "circumcircle" is the open
  half-plane beyond the edge, plus the open edge itself. With that rule, points outside the current hull need
  no special case: the walk lands in a ghost, the cavity takes in the ghosts the point can see, and new ghosts
  appear on the new hull.
- Insertion order. Points are shuffled in rounds of doubling size (BRIO) and sorted along a Hilbert curve within
  each round. The walk then starts next to its target: about 3.3 steps per point at every size measured.

Duplicates are detected and skipped. Collinear input gives no triangles, and the hull comes back as the sorted
points.

### Checks

`empty_circle_violations` tests every triangle against every point, vectorized in NumPy with the same filter and
exact fallback. The property test runs on 10,000 inputs (195,839 points in all, 14.9 seconds): uniform points,
integer grids, cocircular points, points on a line, near-duplicates, clusters, and points on a parabola. For each
it checks that the result has no empty-circle violations, that neighbours agree, that every triangle is
counterclockwise, that Euler's formula V − E + F = 2 holds with the outer face, and that the hull matches
monotone chain.

Against SciPy's Delaunay (Qhull) on uniform points:

| Points | This library | Qhull | Same triangles | Hull, this library | Hull, Qhull |
|---:|---:|---:|---|---:|---:|
| 1,000 | 14.5 ms | 1.3 ms | yes | 1.2 ms | 0.09 ms |
| 10,000 | 135 ms | 15.3 ms | yes | 11.9 ms | 0.65 ms |
| 100,000 | 1.40 s | 0.24 s | yes | 142 ms | 6.4 ms |

Pure Python is 6 to 11 times slower than compiled Qhull, and the gap narrows as the input grows. The Voronoi
vertices also match SciPy's exactly at 1,000 points. On a 300 × 300 integer grid, where every little square has
four points on one circle, 20% of the 2.06 million predicate calls fell back to exact arithmetic, and the 90,000
points took 1.35 seconds with a valid result.

## Voronoi diagrams

The Voronoi cell of a site is the set of points closer to it than to any other site. Its vertices are the
circumcentres of the Delaunay triangles around the site, and two cells share an edge exactly when their sites
share a Delaunay edge. `voronoi_edges` returns those segments plus a ray for each hull edge. `cells` builds each
cell directly by clipping a region (a box, or any convex polygon such as the demo's pointed arch) by the half-plane
of each Delaunay neighbour. Cells are coloured greedily in smallest-last order; a planar graph always has a vertex
of degree at most 5, so 6 colours are enough, and the page spreads them over a palette of 7 so that the colours
stay stable as sites move.

## Lawson flips

A second road to the same answer. The sweep triangulation adds points left to right and joins each one to every
hull edge it can see. It is valid but full of slivers. An interior edge is illegal when the vertex across it is
inside the circumcircle of the triangle on this side; replacing it with the other diagonal of its quadrilateral
makes it legal and raises the smallest of the six angles involved. Each flip makes the sorted list of all angles
larger in lexicographic order, so flipping has to stop, and it can only stop where no edge is illegal: at the
Delaunay triangulation. That is the proof that Delaunay maximizes the minimum angle. On the demo's 75 points the
smallest angle goes from 0.002° to 25.7° over about 250 flips, and the result matches Bowyer–Watson.

Random points in a square made a poor demo at first: thin triangles along the hull survive flipping because no
point lies across their outer edge. The demo now uses a disk with points around its rim.

## Terrain

The elevation grid is 256 × 256 samples, 6.77 km across, centred on the crater of Mount St. Helens, between
1,019 m and 2,536 m (AWS Terrain Tiles, from USGS 3DEP; see `data/ATTRIBUTION.md`).

Greedy insertion (Garland and Heckbert, 1995) starts with the four corners. For each triangle it finds the grid
sample farthest from the triangle's plane and keeps those candidates in a heap. Each step inserts the worst sample
into the Delaunay triangulation, then rescans only the triangles that insertion created. Heap entries carry the
triangle's vertices so that stale ones are recognized and dropped.

| Vertices | Greedy RMS | Greedy worst | Grid RMS | Grid worst |
|---:|---:|---:|---:|---:|
| 50 | 44.1 m | 155 m | 72.5 m | 401 m |
| 100 | 33.0 m | 110 m | 53.1 m | 292 m |
| 200 | 23.2 m | 74 m | 35.1 m | 224 m |
| 500 | 14.2 m | 46 m | 22.0 m | 183 m |
| 1,000 | 9.7 m | 30 m | 15.0 m | 149 m |
| 2,000 | 6.2 m | 19 m | 10.4 m | 110 m |
| 5,000 | 3.4 m | 9.8 m | 6.8 m | 71 m |

The grid column is a regular grid with about as many vertices. To bring the RMS error under 10 m, greedy insertion
needs 967 vertices and the grid 2,304; under 5 m, 2,864 against 8,649. The worst-case error is where the
difference is largest, since greedy insertion goes straight for the crater rim and the lava dome.

![Greedy and grid meshes of Mount St. Helens](results/terrain.png)

## Blue noise

Lloyd's method moves every site to the centroid of its Voronoi cell and repeats. Each step lowers the quantization
energy Σᵢ ∫ over cell i of |x − pᵢ|², and the sites settle into a nearly hexagonal arrangement (a centroidal
Voronoi tessellation). For n sites in the unit square the energy of a perfect hexagonal tiling is 5 / (18√3 n). The
centroid and the second moment of each cell come from fanning it into triangles, in closed form.

Four point sets of 1,024 points, compared by their closest pair (as a share of the hexagonal spacing) and the
power of their spectrum at low frequencies (1 for white noise):

| | Closest pair | Low-frequency power |
|---|---:|---:|
| Random | 0.02 | 0.85 |
| Jittered grid | 0.04 | 0.08 |
| Dart throwing (Poisson disk) | 0.75 | 0.11 |
| Lloyd, 50 steps | 0.67 | 0.08 |

The energy falls from 2.04 times the hexagonal value to 1.08 after 10 steps and 1.029 after 50.

![Point sets and their radial spectra](results/sampling.png)

The stippling demo weights the centroids by a density (the shadows of the mountain's hillshade). Starting a weighted
Lloyd run from uniform points got stuck. On a test density nine times heavier on the right half, the sites stayed
split about evenly between the halves, and another step moved none of them by more than 0.001: a fixed point,
though a poor one. A centroidal tessellation puts site density in proportion to ρ^(2/3), so about 81% of the sites
belong on the right. Each step only moves a site within its own cell, so sites never migrate across the boundary in
numbers. Starting from points drawn from the density (`from_density`) fixes it, and Lloyd then evens out their
spacing.

## Constrained Delaunay

A Delaunay triangulation chooses its own edges, so a polygon's outline can go missing. On the demo's star with a
hexagonal hole, plain Delaunay loses about 9 of the 16 outline edges. `insert_segment` forces an edge in: it walks
from one end to the other through the triangles the segment crosses, removes them, and retriangulates the polygon
on each side of the segment. Each side is filled by choosing, for the base edge, the vertex whose circle through
the base contains no other vertex of that side, then recursing on the two pieces (Anglada, 1997). A vertex lying
exactly on the segment splits it in two; two constraints that cross raise an error. Points inserted later never
cut a constrained edge, because the cavity search does not cross one.

`domain` labels every triangle inside or outside by counting how many constrained edges a path from the outside
has crossed (a breadth-first search where crossing a wall costs 1 and other edges cost 0). The result is the
constrained Delaunay triangulation: every outline edge is present, and every other edge satisfies the empty-circle
test with respect to the points it can see.

## The web page

- The window is a Voronoi diagram clipped to a pointed arch, with lead between the cells. Click to add a site, drag
  to move one, right-click to remove one. "Even them out" runs Lloyd's method inside the arch until the sites stop
  moving. The triangulation can be drawn on top, and hovering shows a triangle's empty circle.
- Kettner's grid in floating point or exact, and the failure table, with a button that reruns it on new inputs.
- The flip animation, with the smallest angle after each flip.
- Mount St. Helens in 3D (drag to turn it) with a slider from 20 to 3,000 vertices, and a map of the mesh over the
  hillshade or the error.
- Four kinds of point sets with their spectra, and a stippled drawing of the mountain.
- The star, a lancet window with a rose, or a shape you draw, triangulated plain or constrained.
- The comparison with Qhull.

The page's design is a church window: glass in dark lead, gold for the triangulation, ruby for floating point
and cobalt for exact answers.

## Limitations

- Pure Python is 6 to 11 times slower than Qhull. The point location walk and the cavity search are the
  bottleneck; a compiled version would be the next step.
- Exact fallback uses big integers, not Shewchuk's adaptive expansions, so a hard input costs about 9 times a
  float test instead of a little more.
- Constrained edges may not cross. Intersecting constraints would need new vertices at the crossings.
- No refinement: the constrained triangulation keeps the thin triangles that the outline forces (the smallest angle
  in the star is about 4.6°). Ruppert's or Chew's algorithm would add Steiner points to fix that.
- Removing a point means rebuilding. The demo rebuilds on every change, which is fast enough at a few hundred sites.

## Bugs worth remembering

The terrain test on a flat plane never finished: rounding left errors around 10⁻¹⁴ everywhere, so greedy insertion
kept inserting points that improved nothing. Errors now count only above 10⁻⁹ of the elevation range.

The demo's constrained triangulation of a drawn shape filled only part of it with points. The fill took the first
80 points of a dart-throwing run, and dart throwing places points in a growing front, so the first 80 sat in one
corner. It now generates points at a density that leaves about the right number inside and keeps them all.

## References

Shewchuk, "Adaptive Precision Floating-Point Arithmetic and Fast Robust Geometric Predicates" (1997). Kettner,
Mehlhorn, Pion, Schirra and Yap, "Classroom examples of robustness problems in geometric computations" (2008).
de Berg, Cheong, van Kreveld and Overmars, *Computational Geometry: Algorithms and Applications*. Bowyer,
"Computing Dirichlet tessellations" (1981); Watson, "Computing the n-dimensional Delaunay tessellation" (1981).
Amenta, Choi and Rote, "Incremental constructions con BRIO" (2003). Lawson, "Software for C¹ surface
interpolation" (1977). Anglada, "An improved incremental algorithm for constructing restricted Delaunay
triangulations" (1997). Garland and Heckbert, "Fast Polygonal Approximation of Terrains and Height Fields" (1995).
Lloyd, "Least squares quantization in PCM" (1982). Du, Faber and Gunzburger, "Centroidal Voronoi Tessellations"
(1999). Bridson, "Fast Poisson Disk Sampling in Arbitrary Dimensions" (2007).

Elevation data: AWS Terrain Tiles, from USGS 3DEP (see `data/ATTRIBUTION.md`).
