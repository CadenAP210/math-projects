# Rigid-body physics engine

A 3D rigid-body physics engine written from scratch in Python with NumPy. It handles boxes, spheres and any convex
polyhedron with friction, restitution, resting contact and stacking, plus hinge and distance joints. Every claim below is measured by
`scripts/analyze.py` or checked by a test.

One step of the world does this:

1. **Integrate velocities.** Apply gravity, then the gyroscopic term `−ω × Iω`. Orientation is a unit quaternion, and
   the world-frame inertia is `R I Rᵀ`.
2. **Find contacts.** A bounding-sphere broadphase, then exact narrowphase tests. Box–box uses the separating axis
   theorem over 15 axes: 3 face normals from each box and 9 edge–edge cross products. Face contacts come from
   Sutherland–Hodgman clipping of the incident face against the reference face, reduced to at most 4 points.
3. **Solve.** Sequential impulses, which is projected Gauss–Seidel on the contact and joint rows `J v = b`. Each row's
   impulse is `λ = (b − Jv) / (J M⁻¹ Jᵀ)`.
   - The normal impulse's running total is clamped at zero or more.
   - Friction is a box clamped at `μ` times the normal impulse.
   - Joint rows are left unclamped.
4. **Integrate positions** with the new velocities. This is semi-implicit Euler, which is symplectic.

## Results

| Check | Result |
|---|---|
| Spring–mass energy after 100 periods at dt = T/31 | explicit Euler **×10²⁷**, semi-implicit Euler **within 5.3%**, velocity Verlet **within 0.25%** (both bounded, no drift) |
| Box spun about its unstable middle axis for 20 s | turns over **5 times**; kinetic energy **kept to 2 × 10⁻¹²** with the implicit midpoint rule (backward Euler loses 12%, explicit gains 15%) |
| Five-level pyramid, 15 boxes, 10 s | largest drift **0.2 mm**, every box at rest |
| Eight-box tower, 12 iterations | fastest box **0.023 m/s** warm started vs **0.33 m/s** cold |
| Newton's cradle, 5 balls | **99.9%** of the first ball's speed reaches the last; other balls keep **< 0.1%**; energy **99.5%** after 4 s |
| Pendulum on a distance joint, hinged bar | period within **1%** of theory; joint error **< 5 mm** |
| EPA depth vs the separating axis test, 1,586 overlapping box pairs | worst error **1.1 × 10⁻¹⁵ m** |
| GJK distance vs the exact box–sphere formula, 1,843 separated pairs | worst error **3.6 × 10⁻¹⁵ m** |
| 14 mixed polyhedra dropped in a heap | all **at rest** after 8 s (fastest 7 × 10⁻¹⁶ m/s), each on a face |

![Energy drift](results/energy_drift.png)
![Spinning box](results/gyroscope.png)
![Stacking](results/stacking.png)
![Newton's cradle](results/cradle.png)

## Stretch goal: GJK and EPA for any convex shape

`rigid/convex.py` builds a shape from nothing but a list of points. The hull is found by brute force: a plane through
three points is a face plane exactly when every point lies on one side. Volume, centre of mass and the full inertia
tensor come from splitting the solid into tetrahedra, using
`∫ x xᵀ dV = V/20 (aaᵀ + bbᵀ + ccᵀ + ssᵀ)` with `s = a + b + c` for each one. The tests check a cube against the box
formula and a regular tetrahedron against `m a²/20`.

`rigid/gjk.py` handles collision between any two of these, or with boxes and spheres, through the Minkowski
difference `D = A − B`. D is never built. Both algorithms only call its support function `s_A(d) − s_B(−d)`.

- **GJK** walks a simplex toward the origin and returns the distance between the shapes. That distance also feeds the
  speculative contacts.
- **EPA** takes over when D contains the origin. It grows a polytope out to D's boundary, and the nearest face gives
  the penetration depth and normal.
- **Spheres** enter as a centre point plus a radius, so GJK and EPA only ever see polyhedra and points and stay exact.

EPA gives a single deepest point, and a polyhedron resting on one point pivots about it. So the EPA normal picks a
reference face and an incident face, and the incident face is clipped against the reference face. This is the same
clipping as box–box, and it gives a full contact patch. Edge-on-edge contacts keep the single point.

One bug worth recording: GJK's distance must shrink every iteration, but on a nearly flat simplex rounding sent it from
10⁻⁶ back up to 0.048, and it cycled forever. A relative stopping test can't catch this near zero distance. There are
now two guards:

- An absolute stopping test. It uses the bound `|v| − dist ≤ (v·v − v·w)/|v|` and stops once that bound is under 1 nm.
- A monotonicity guard that keeps the previous simplex if an iteration fails to improve.

## Choices worth explaining

**The gyroscopic term uses the implicit midpoint rule.** The torque-free Euler equation `I ω̇ = −ω × Iω` is stepped by
solving

```
f(ω) = I(ω − ω₀) + dt · m × (I m) = 0,    m = (ω + ω₀)/2
```

with three Newton iterations in the body frame, where `I` is constant. The midpoint rule conserves every quadratic
invariant of the flow, so kinetic energy `½ ωᵀIω` and `|Iω|` are conserved exactly. Catto's backward-Euler version,
the usual choice in games, is stable but lost 9% of the energy in a 10 s tumble.

**Warm starting matches contacts by position, not by feature.** Each contact remembers its impulse, and the next step
starts from it. Feature IDs, meaning which face or edge made the contact, flicker between two equal-sized stacked boxes
because the top face of one ties with the bottom face of the other. Contacts are therefore matched by where they sit
in both bodies' local frames, within 2 cm. The face choice itself is biased: the older body's face wins ties, and an
edge axis must be clearly shallower than a face axis to be used.

**Speculative contacts.** Pairs up to 2 cm apart get a contact with negative depth, and the solver allows them to
close at most that gap in one step. This stopped resting contacts flickering at zero depth, which had been rocking
stacks.

**A relax pass.** After positions move, a few more solver iterations run without the position-correction bias, so the
Baumgarte push-out (β = 0.2, 5 mm slop) doesn't leave velocity behind that makes stacks hop.

## Three things that took debugging

1. **A bounce of zero glued bodies together.** The normal row's target velocity was `max(bounce, bias)`. For a
   speculative contact the bias is negative: "you may approach at up to gap/dt." With no bounce, `bounce = 0` won the
   `max`, which said "you may not approach at all." Bodies 1 cm apart then stuck across the gap. The symptom was a
   Newton's cradle in which all five balls left at 0.2 m/s together. Bounce now applies only when the contact
   actually closes during the step.
2. **The cradle needed time of impact.** A bounce inside a speculative gap moved the ball at the bounce velocity for
   the whole step, so it reversed up to one step's travel short of touching. Over a few collisions that error went
   into the wrong ball. The target for the step is now the true average velocity: close the gap at `|vn|` for
   `τ = gap/|vn|`, then leave at `e|vn|` for the rest. Energy over 4 s went from 75% to 99.5%. A test drops a ball
   1 mm from a wall and checks it lands exactly where the analytic bounce puts it.
3. **Dominoes that wouldn't fall.** Giving the first domino a spin about its centre of mass drove its back corner
   into the floor, and the contact cancelled the spin. A finger push rotates it about its front bottom edge, so the
   start condition is `v = ω × (x − pivot)`.

## Known limitations

- Sequential impulses converge slowly through tall stacks: the 12-box tower still moves at 0.07 m/s after 30
  iterations. The fixes are more iterations, sub-stepping, or a direct solver for the contact islands.
- The cradle's pairwise collisions are resolved one contact per step. Balls closer than one step's travel (impact speed
  × dt) hand over the momentum imperfectly, so the gap must be at least that. Over many swings the balls drift toward
  moving together, which real cradles also do, though for a different reason.
- There is no continuous collision detection for thin, fast bodies. Speculative contacts catch most tunnelling at
  normal speeds.
- The convex hull is brute force, which is fine for the tens of vertices a game shape has but not for scanned meshes
  with thousands. Quickhull would be the next step.

## Run it

```bash
pip install numpy pytest matplotlib
python -m pytest -q          # 116 tests, about 50 s
python scripts/analyze.py    # about 2 minutes; writes results/
```

For the web page, serve the repository root (`python3 -m http.server`) and open `17-rigid-body-physics/web/`. The page
runs this package in the browser with Pyodide and draws each frame on a canvas. Python compiled to WebAssembly runs
about 2.2× slower than CPython, so the page steps at 1/60 s (the cradle at 1/240 s) and shows a slow-motion factor
when a scene costs more than real time.

## Layout

| File | What it does |
|---|---|
| `rigid/integrators.py` | Explicit Euler, semi-implicit Euler and velocity Verlet on a spring, with energy-drift measurement |
| `rigid/quat.py` | Quaternion product, rotation, normalisation and integration |
| `rigid/body.py` | Bodies, box and sphere inertia, the gyroscopic step (midpoint, backward, explicit) |
| `rigid/collision.py` | Sphere–sphere, box–sphere, box–box (SAT, clipping, edge–edge); GJK/EPA contacts with face clipping for everything else |
| `rigid/world.py` | Broadphase, constraint rows, warm starting, the Gauss–Seidel sweep, the step |
| `rigid/joints.py` | Distance and hinge joints as equality constraint rows |
| `rigid/convex.py` | Convex polyhedra from points: hull, volume, centre of mass, inertia; regular solids and prisms |
| `rigid/gjk.py` | GJK distance, EPA penetration, support functions |
| `rigid/scenes.py` | Pyramid, tower, cradle, dominoes, bridge, polyhedra heap, tumbling box |
| `web/` | The browser demo (`bridge.py` is the Python side, `render.js` the plate) |

References: van den Bergen, *Collision Detection in Interactive 3D Environments* (GJK); Catto, *Iterative Dynamics with Temporal Coherence* (GDC 2005) and *Solver2D* (2024); Ericson,
*Real-Time Collision Detection*; Hairer, Lubich and Wanner, *Geometric Numerical Integration*.
