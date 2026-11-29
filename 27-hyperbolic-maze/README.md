# Roundel: a maze on the hyperbolic plane

A maze game on the {7,3} tiling of the hyperbolic plane, drawn in the Poincaré disk. Every room is a heptagon,
three meet at every corner, and all are the same size. The walker stays at the centre while the floor moves under
them by Möbius transformations. A compass that is never turned drifts by the area of every loop walked. Closed
worlds built from PSL(2, p) let the maze wrap around a surface with holes. The page `web/index.html` runs it all in
the browser through Pyodide.

```
python3 scripts/analyze.py        # every number below → results/metrics.json, results/analyze.log (about 5 s)
python3 -m pytest tests           # 27 tests
python3 ../serve.py               # then open http://127.0.0.1:8765/27-hyperbolic-maze/web/
```

## Geometry

`hyper/mobius.py` stores each orientation-preserving isometry of the disk as a pair (a, b) acting by
z ↦ (az + b)/(b̄z + ā) with |a|² − |b|² = 1, the group SU(1,1). Composition is a 2 × 2 matrix product. The module
also has hyperbolic distance, angles, geodesics (circles meeting the rim at right angles), and the Klein and
half-plane models. Areas come from Gauss–Bonnet and, independently, from integrating the area element in the
Klein model, where a polygon's sides are straight. Over 400 random triangles, some with corners 19 units out, the
two areas agree to 9 × 10⁻¹³. The heptagon comes out at π/3 to 2 × 10⁻¹⁵.

## The tiling

`hyper/tiling.py` builds {p, q} from two maps. A turns tile 0 by 2π/p, and B is the half-turn about the midpoint of
its edge 0. The neighbour of tile t across edge k is M[t]·A^k·B, so every tile carries the Möbius map of its own
frame, and the shared edge is found by comparing frames. New tiles are deduplicated by their centres'
hyperboloid coordinates, read straight off the matrix (x + iy = 2ab, t = |a|² + |b|²), so nothing cancels however
far out a tile is.

Rooms per ring come out 1, 7, 21, 56, 147, 385, 1,008, 2,639, 6,909, 18,088, following aₙ = 3aₙ₋₁ − aₙ₋₂. The ratio
converges to φ² = 2.61803, and the share of rooms on the outer ring to 1 − 1/φ² = 0.618. A flat disk of square
rooms has 7.9% of its 1,617 rooms on the edge and 1.9% at 29,257.

| rooms | on the outer ring (hyperbolic) | on the edge (flat disk) |
|---:|---:|---:|
| 232 | 63.4% | 20.6% |
| 1,625 | 62.0% | 7.9% |
| 29,261 | 61.8% | 1.9% |

## Mazes

`hyper/maze.py` makes spanning trees of the room graph three ways:

- Wilson's algorithm (loop-erased random walks), which gives every spanning tree the same chance. The test counts
  all 16 trees of K₄ over 16,000 runs and passes a chi-square test.
- A randomised depth-first backtracker.
- Randomised Kruskal.

Extra doors can be opened to make loops. On a 6-ring maze (1,625 rooms), averaged over 8 mazes, against a flat disk
with the same number of rooms:

| maze | floor | dead ends | doors from centre to rim | rings | ratio |
|---|---|---:|---:|---:|---:|
| Wilson | hyperbolic | 35% | 19.6 | 6 | 3.3× |
| Wilson | flat | 30% | 104.9 | 22.7 | 4.6× |
| backtracker | hyperbolic | 11% | 310.2 | 6 | 51.7× |
| backtracker | flat | 11% | 506.3 | 22.7 | 22.3× |
| Kruskal | hyperbolic | 37% | 23.0 | 6 | 3.8× |
| Kruskal | flat | 31% | 74.4 | 22.7 | 3.3× |

A random walker escapes. The probability of being back in the first room after 8 steps is exactly 1.60% here and
7.48% on a flat square grid. The walk is a random product of the maps A^k·B, so its distance from the start can be
read off the matrix as cosh d = |a|² + |b|². It grows linearly at 0.285 per step (0.261 room widths per step).
After 4,000 steps that puts it about 1,045 rooms away, against about 56 on a flat grid.

## The compass

`hyper/transport.py` carries a needle by parallel transport. Sliding along a geodesic keeps its angle to the path,
and turning to face a door turns the walker, not the needle. The turn after a closed walk is computed two ways:

- by the bookkeeping rule the game uses at each door;
- by composing the actual sliding maps, aimed geometrically at each next room, and comparing with the final room's
  stored map at the end.

The enclosed area is counted separately, as the winding number of the walk around each tiling corner (in the Klein
model, where the walk's sides are straight), times π/7, the area of one dual triangle. Over 1,500 random loops the
two turns agree to 7.4 × 10⁻¹⁴, and the turn equals minus the area to 2.4 × 10⁻¹⁶. That is Gauss–Bonnet for
curvature −1: an anticlockwise loop around one corner turns the compass 25.7° clockwise. The game logs every loop
you close and has Python check it.

## Closed worlds (the stretch goal)

`hyper/surface.py` searches PSL(2, p) for a of order 7 and b of order 2 with (ab)³ = 1 that generate the whole
group. Then A ↦ a, B ↦ b is a homomorphism from the tiling's symmetry group, and gluing rooms with the same coset
of ⟨a⟩ gives a closed surface tiled by heptagons. Rooms, doors and corners are counted from the room graph alone
(corners by following each corner around its three rooms), and the genus follows from the Euler characteristic.

| p | rooms | doors | corners | genus | symmetries = 84(g − 1) |
|---:|---:|---:|---:|---:|---:|
| 7 (Klein quartic) | 24 | 84 | 56 | 3 | 168 |
| 13 | 156 | 546 | 364 | 14 | 1,092 |
| 29 | 1,740 | 6,090 | 4,060 | 146 | 12,180 |

Each one reaches Hurwitz's bound on the number of symmetries. In the game the view shows the endless plane with
every room labelled by its room on the surface, so the same room appears many times. Python moves the walker by
right-multiplying in the group and redraws the labels.

## Precision

The outer corners of the 7-ring maze are 6 × 10⁻⁴ from the rim, and from a room on the rim the far side of the maze
is 4 × 10⁻⁷ from it. The game reads each room's stored map after every step instead of composing steps onto the
camera. For comparison, composing 100,000 random steps drifts by only 3 × 10⁻⁸ in hyperbolic distance, with
|a|² − |b|² − 1 at 1.3 × 10⁻¹¹.

## The page

- **The game.** Turn with the arrow keys or click a neighbouring room. Find the lantern. The compass sits beside the
  maze, and the log below it records every loop you close.
- **Views.** Three maps of the same floor (Poincaré disk, Klein disk, half-plane), a route hint, and a sight line
  to the lantern, which is a straight radius because you are at the centre.
- **Below the game.** A triangle you can drag, with both area calculations from Python, then charts of growth,
  random walks and holonomy, and the tables above.

Python is ready in about 2 to 4 s in headless Chrome.

## Sources

- H. Poincaré, "Théorie des groupes fuchsiens", Acta Mathematica 1, 1882.
- F. Klein, "Ueber die Transformation siebenter Ordnung der elliptischen Functionen", Mathematische Annalen 14, 1878.
- A. Hurwitz, "Über algebraische Gebilde mit eindeutigen Transformationen in sich", Mathematische Annalen 41, 1893.
- H. S. M. Coxeter, *Non-Euclidean Geometry*, 1942.
- D. B. Wilson, "Generating Random Spanning Trees More Quickly than the Cover Time", STOC 1996.
- H. Kesten, "Symmetric Random Walks on Groups", Transactions of the AMS 92, 1959.
- N. D. Elkies, "The Klein Quartic in Number Theory", in *The Eightfold Way*, MSRI Publications 35, 1999.
