# Finite element solver

A P1 finite element solver written from scratch in Python and NumPy:

- a Bowyer–Watson Delaunay triangulator, and a conforming mesher for polygons with holes built on it;
- uniform (red) refinement and newest-vertex bisection, with boundary tags carried through refinement and new
  points on curved boundaries moved onto the curve;
- a compressed-sparse-row matrix and Jacobi-preconditioned conjugate gradients;
- Poisson's equation with Dirichlet and natural boundary conditions;
- a residual error estimator and adaptive refinement with Dörfler marking;
- the stretch goal: plane-stress linear elasticity with vector P1 elements, a Zienkiewicz–Zhu stress-recovery
  indicator, and a loaded shelf bracket rendered as it would look in a polariscope.

SciPy and SymPy appear only in the tests, as references. The web page needs NumPy and nothing else.

![L² and H¹ errors against h, with measured slopes](results/convergence.png)

## Deriving the weak form

Start from −Δu = f in a domain Ω, with u = 0 on its boundary ∂Ω. Take any test function v that is also zero on
∂Ω, multiply, and integrate over Ω:

    −∫_Ω (Δu) v dx = ∫_Ω f v dx.

Integrate by parts. This is the divergence theorem applied to v∇u, using div(v∇u) = ∇v·∇u + v Δu:

    ∫_Ω ∇u·∇v dx − ∫_∂Ω (∂u/∂n) v ds = ∫_Ω f v dx.

The boundary term vanishes because v = 0 on ∂Ω. What is left is the weak form: find u in H¹₀(Ω) such that

    a(u, v) = ∫_Ω ∇u·∇v dx = ∫_Ω f v dx = ℓ(v)   for every v in H¹₀(Ω).

Only first derivatives appear, so u need not be twice differentiable. A function that is continuous and
linear on each triangle has square-integrable first derivatives, so it belongs to H¹. The bilinear form a is
symmetric. It is also coercive on H¹₀: by Poincaré's inequality, a(v, v) = ‖∇v‖² ≥ c‖v‖²_H¹. So the
Lax–Milgram theorem gives exactly one solution.

When part of the boundary is not Dirichlet, v need not vanish there. The boundary term then becomes
∫ (∂u/∂n) v ds, and a prescribed flux enters as data. Leaving it out imposes ∂u/∂n = 0 "naturally", which
is what the mixed-boundary test checks.

**Discretising.** Let V_h be the continuous, piecewise-linear functions on the mesh that vanish on ∂Ω. Its
basis is the hat functions: φ_j is 1 at node j, 0 at every other node, and linear on each triangle. Writing
u_h = Σ U_j φ_j and testing with each φ_i gives K U = F, where

    K_ij = ∫ ∇φ_i · ∇φ_j,   F_i = ∫ f φ_i.

K is symmetric positive definite, and sparse because φ_i and φ_j overlap only when nodes i and j share an
edge. So conjugate gradients applies.

**One triangle.** Restricted to a triangle, the three hats are its barycentric coordinates λ₀, λ₁, λ₂. Their
gradients are constant. With twice the signed area D = (x₁ − x₀)(y₂ − y₀) − (x₂ − x₀)(y₁ − y₀), the gradient
of λ₀ is ((y₁ − y₂)/D, (x₂ − x₁)/D), and the others follow by cycling the indices. Each gradient points from
the opposite edge towards its own vertex and has length 1/height. The local matrix is |area| · GᵀG.

For the right triangle (0,0), (1,0), (0,1) this gives ½[[2, −1, −1], [−1, 1, 0], [−1, 0, 1]], which is the
hand calculation the PDF's pitfall note asks for. An off-diagonal entry equals −½ cot of the angle opposite
that edge. The test suite checks both of these, along with invariance under rotation, translation and
scaling. It also checks that listing the vertices clockwise only permutes the matrix. That would not hold if
the signed area were used without its absolute value: a clockwise triangle would then contribute a negative
definite block.

**Error estimates.** Céa's lemma says u_h is the best approximation from V_h in the energy norm. Interpolation
theory bounds that best approximation by C h |u|_H². This gives ‖∇(u − u_h)‖ = O(h). A duality argument, the
Aubin–Nitsche trick, gains another factor of h in L², so ‖u − u_h‖ = O(h²).

## Results

**Manufactured solution.** Take u = sin πx sin πy on the unit square, so f = 2π²u. Then refine uniformly six
times.

| h | unknowns | L² error | H¹ error | CG steps | solve |
|---:|---:|---:|---:|---:|---:|
| 0.440 | 6 | 8.48 × 10⁻² | 8.62 × 10⁻¹ | 6 | < 1 ms |
| 0.220 | 37 | 2.18 × 10⁻² | 4.38 × 10⁻¹ | 22 | < 1 ms |
| 0.110 | 177 | 5.49 × 10⁻³ | 2.20 × 10⁻¹ | 48 | 1 ms |
| 0.0550 | 769 | 1.37 × 10⁻³ | 1.10 × 10⁻¹ | 101 | 4 ms |
| 0.0275 | 3,201 | 3.44 × 10⁻⁴ | 5.51 × 10⁻² | 208 | 31 ms |
| 0.0137 | 13,057 | 8.60 × 10⁻⁵ | 2.75 × 10⁻² | 422 | 0.20 s |
| 0.0069 | 52,737 | 2.15 × 10⁻⁵ | 1.38 × 10⁻² | 853 | 1.6 s |

- **The measured slopes are 1.997 in L² and 0.999 in H¹.** Theory predicts 2 and 1.
- **CG step counts grow like h^−1.05.** The condition number of K grows like h⁻², and CG needs about √κ
  steps.
- **Elasticity converges at the same rates.** The manufactured displacement is (sin πx sin πy, xy(1 − x)(1 − y)),
  with the body force derived by SymPy. The slopes are 1.991 in L² and 0.998 in H¹.

| Check | Result |
|---|---|
| Delaunay against `scipy.spatial.Delaunay` | same triangles on square and hexagonal lattices; on random points every circumcircle is empty, and at most a few convex-hull slivers are missing |
| Linear solution on a distorted mesh (patch test) | reproduced to 10⁻⁹, for Poisson and for elasticity |
| Rigid motions in elasticity | exactly three zero eigenvalues of K |
| Cantilever, L/D = 10, tip load | tip deflection 4.0149 on the finest mesh, extrapolated 4.024. Timoshenko beam theory gives 4.031 and Euler–Bernoulli 4.000 |
| −Δu = 1 on a square, as Prandtl's torsion function | torsion constant J = 0.1406 a⁴, the classical value |
| Bending stress at the beam's clamp | within 10% of M c / I |

## Adaptive refinement on the L-shape

On the L-shaped domain (−1, 1)² without one quadrant, u = r^(2/3) sin(2θ/3) is harmonic, and it vanishes on the
two sides that meet at the re-entrant corner. Its gradient blows up like r^(−1/3), so u is not in H². Uniform
refinement then converges in H¹ only as N^(−1/3), where N is the number of unknowns. The optimal rate for P1
is N^(−1/2).

The adaptive loop is SOLVE → ESTIMATE → MARK → REFINE:

- **Estimate.** On each triangle, η_T² = h_T² ‖f‖²_T + ½ Σ_E h_E ‖[∂u_h/∂n]‖²_E. The second term sums the
  jumps of the normal derivative across the triangle's interior edges. For P1, Δu_h = 0 inside each triangle,
  so the only element residual is f.
- **Mark.** Dörfler's criterion with θ = 0.5: the fewest triangles whose η² add up to half the total.
- **Refine.** Newest-vertex bisection. Before splitting, any triangle with an edge marked for splitting also
  has its own refinement edge marked, and this repeats until nothing changes. That closure is what keeps
  the mesh free of hanging nodes. Each triangle then needs at most two rounds of bisection.

| | measured rate | H¹ error near 45,000 unknowns |
|---|---:|---:|
| uniform | N^−0.320 | 1.96 × 10⁻² (44,545 unknowns) |
| adaptive | N^−0.504 | 3.98 × 10⁻³ (46,715 unknowns) |

- **Adaptive is 4.9 times as accurate at the same size.** Uniform refinement needs 179,201 unknowns to
  reach the error adaptive refinement reaches with about 4,500.
- **The estimate stays a steady 2.8 to 3.5 times the true error.** The loop never knows the exact solution,
  and that is what lets it refine in the right places.

![Error against unknowns, and the adaptive mesh](results/lshape.png)

## Stretch goal: elasticity and the bracket

**Weak form.** Plane stress has the same weak form with stress in place of the gradient: ∫ σ(u) : ε(v) t dA
= ∫ b·v t dA + ∫ g·v t ds. Here ε = ½(∇u + ∇uᵀ), σ = D ε (Hooke's law for a thin plate), and t is the
thickness. On each triangle the strain is B u_e, with B (3 × 6) built from the same barycentric gradients, and
the local matrix is t · area · BᵀDB.

**The bracket.** The bracket is L-shaped, 120 mm by 120 mm with 24 mm legs, and made of polycarbonate
(E = 2.4 GPa, ν = 0.38, 6 mm thick). It is fixed at the edges of two bolt holes and loaded on the tip of its
arm. Its mesh is graded by the Zienkiewicz–Zhu indicator: the indicator compares element stresses with their
area-weighted nodal average, Dörfler marks at θ = 0.3, and newest-vertex bisection refines.

**A sharp inside corner has no peak stress.** The table shows the peak of σ₁ − σ₂ near the inner corner under
a 20 N load as the mesh is refined:

| inner corner | ~800 unknowns | ~1,300 | ~2,800 | ~7,000 | ~17,000 |
|---|---:|---:|---:|---:|---:|
| sharp | 2.6 MPa | 6.6 | 12.4 | 23.6 | 43.7 |
| 4 mm fillet | 6.0 | 7.8 | 7.3 | 7.7 | 7.9 |
| 8 mm fillet | 4.9 | 5.7 | 5.6 | 5.8 | 5.9 |
| 16 mm fillet | 4.2 | 4.4 | 4.7 | 4.8 | 4.8 |

- **Each fillet converges, and a bigger fillet gives a lower peak.**
- **The sharp corner never converges.** Its peak grows roughly 1.9 times per doubling of unknowns. Near a
  270° re-entrant corner, elastic stress behaves like r^(−0.46), which is infinite at the corner itself, so
  every refinement finds a bigger number.

The solver can't flag this, because it returns a finite number at every mesh size. Only a convergence study
shows that the number is meaningless.

![Peak stress against refinement, and the 8 mm bracket's von Mises stress](results/bracket.png)

**The web page.** The page draws the bracket the way a photoelastic model looks between crossed circular
polarisers:

- **Fringe order.** It is t(σ₁ − σ₂)/f_σ, with f_σ = 7 N/mm per fringe.
- **Colour.** Each pixel sums sin²(π δ/λ) over the visible spectrum against the CIE 1931 colour-matching
  functions. This produces the Michel-Lévy sequence (black, grey, white, yellow, red, violet, blue…), and a
  sodium lamp gives black and yellow bands instead.
- **Load.** Stress is linear in the load, so the page solves once for a 1 N load in x and once in y. Every
  other load is a weighted sum of those two, which makes dragging the load instant.

## The web page

`web/` runs the solver in the browser through Pyodide. It has five parts:

- the bracket in the polariscope, with four corner shapes and a draggable load;
- one triangle with draggable corners, showing its local matrix and the clockwise sign bug;
- a drawing board that meshes any polygon you click out and solves −Δu = 1 on it, with the CG residual
  history;
- the convergence study, run live up to 13,000 unknowns;
- the adaptive loop, one step at a time, plus the corner study.

Run `python3 serve.py` from the repository root, then open <http://localhost:8765/02-finite-element-solver/web/>.

## Bugs worth remembering

- **The error estimator summed by edge instead of by element.** The jump terms were scattered with the edge
  index as the bin, so the indicators belonged to the wrong triangles. Adaptivity still "worked" but refined
  in the wrong places. The fix was a one-word change from `flat` to `elem`. The test that the corner gets the
  smallest triangles is there because of it.
- **A thin domain broke the expected mesh size.** The mesher keeps lattice points clear of every boundary
  piece by its radius plus 0.45 h, and in a beam only 1 mm deep that empties the middle. The test now allows
  1.8 h instead of 1.6 h. Laplacian smoothing (kept only when it improves the worst triangle) recovers most of
  the quality.
- **A sharp corner looked tamer than an 8 mm fillet** on a coarse mesh: 5.6 MPa against 5.5. That isn't a bug.
  It is the singularity. The mesh decides the answer, which is exactly what the corner study shows.
- **Bowyer–Watson and rounding.** When points are cocircular, as on a square lattice, a triangle far from the
  new point can be flagged as having it inside its circle. Joining the point to that triangle folds the mesh.
  The cavity is now grown outwards from the triangle that contains the point, so it is always connected.

## Running it

```
pip install -e ".[dev]"
python3 -m pytest              # 41 tests, about 8 s
python3 scripts/analyze.py     # about 50 s; writes results/ and data/results.json
```
