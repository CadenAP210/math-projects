# Wake: stable fluids and a lattice Boltzmann wind tunnel

Two solvers for the incompressible Navier–Stokes equations, written from scratch in NumPy, with no fluid or PDE
libraries. One is Stam's stable fluids, an ink tank you stir with the mouse. The other is a D2Q9 lattice Boltzmann
gas, a wind tunnel where a Kármán vortex street forms behind whatever you put in it. Each is checked against an exact
solution or a classic experiment. The page `web/index.html` runs both in the browser through Pyodide, one worker
each.

```
python3 scripts/analyze.py          # every number below → results/metrics.json, results/analyze.log (about 11 min)
python3 scripts/analyze.py --quick  # the same without re-running the nine cylinder cases (about 1 min)
python3 -m pytest tests             # 37 tests, a few seconds
python3 ../serve.py                 # then open http://127.0.0.1:8765/28-fluid-simulator/web/
```

## Stable fluids

`flow/stable.py` keeps the velocity on an N × N grid of cell centres over the unit square and splits each step
into pieces:

- **Advection.** Each cell centre is traced back along the flow (a midpoint step) and the old field is
  interpolated there. The new value is an average of old ones, so it can never grow, and the scheme is stable at
  any time step.
- **Diffusion.** The diffusion step multiplies each Fourier mode by exp(−ν|k|²Δt), which is the exact solution of
  the heat equation.
- **Projection.** Each Fourier mode loses its component along k. This is the Helmholtz–Hodge split: what is left
  has zero spectral divergence.

The periodic domain uses the FFT directly. The box with free-slip walls uses the same FFT on a mirrored grid, twice
as wide and twice as tall. On that grid u is odd across the x walls and even across the y walls, and v the other
way round. The projection keeps those symmetries, so no fluid crosses a wall. The Nyquist mode of an even grid
has no well-defined derivative and is given k = 0. Without that, the projection is not idempotent: projecting
twice changed the field by 0.15.

On random 64 × 64 velocity fields:

| domain | max \|∇·u\| before | after | projecting twice changes it by | energy kept |
|---|---:|---:|---:|---:|
| periodic | 593 | 1.2 × 10⁻¹³ | 8.9 × 10⁻¹⁶ | 49.2% |
| box | 554 | 1.4 × 10⁻¹³ | 8.9 × 10⁻¹⁶ | 50.6% |

In the periodic case the kept and removed parts are orthogonal to 10⁻¹⁶, and the removed part is curl-free.
Stepping random swirls at a Courant number of 8 for 60 steps, the energy never rose; it only fell, from 0.495 to
0.003.

### Numerical viscosity

The Taylor–Green vortex u = U sin 2πx cos 2πy, v = −U cos 2πx sin 2πy is a steady solution of the Euler equations.
With no viscosity it should not decay at all, so any decay measures the scheme's own viscosity. Advection comes in
three versions:

- semi-Lagrangian;
- MacCormack (Selle et al. 2008), with its limiter falling back to the semi-Lagrangian value wherever the correction
  leaves the range it interpolated from;
- MacCormack without the limiter.

| | n = 32 | 64 | 128 | order in h |
|---|---:|---:|---:|---:|
| semi-Lagrangian | 5.8 × 10⁻³ | 3.1 × 10⁻³ | 1.6 × 10⁻³ | 0.93 |
| MacCormack, limited | 1.9 × 10⁻³ | 9.5 × 10⁻⁴ | 4.8 × 10⁻⁴ | 0.99 |
| MacCormack, unlimited | 1.8 × 10⁻³ | 9.3 × 10⁻⁴ | 4.8 × 10⁻⁴ | 0.95 |

(Courant number ½, so Δt shrinks with h.) MacCormack cuts the numerical viscosity by a factor of 3 but is still
first order. Two more experiments show why:

- **Advection alone.** A smooth bump carried once around the torus by a uniform wind converges at order 0.83
  (semi-Lagrangian), 1.39 (limited MacCormack, whose limiter trips at every extremum) and 1.99 (unlimited).
- **Changing the time step at n = 128.** The semi-Lagrangian viscosity hardly changes (order −0.06 in Δt), because
  it comes from interpolation. The unlimited MacCormack viscosity halves each time Δt does (order 0.99).

So once advection is second order, what is left is the first-order operator splitting in time. With ν = 0.01 the
effective viscosity measured at n = 64 is 0.01040.

Optional extras: vorticity confinement (Fedkiw, Stam & Jensen 2001), buoyancy, and dye diffusion.

## Lattice Boltzmann

`flow/lbm.py` is the D2Q9 lattice with BGK collisions. Each node holds nine populations f_i. Each step, every node
relaxes its populations toward the local equilibrium with time constant τ, then each population streams one node
along its velocity. Chapman–Enskog expansion turns this into Navier–Stokes with ν = (τ − ½)/3. The pieces:

- **Walls.** Halfway bounce-back, with momentum added at the moving lid of the cavity.
- **Forcing.** Guo's scheme, for body forces.
- **Inflow and outflow.** Equilibrium inflow and zero-gradient outflow, for the tunnel.
- **Forces on obstacles.** Momentum exchange.
- **Speed.** The equilibrium is built from the four ± pairs of directions, which share their even part.

The tests check that the equilibrium has the right moments, including the momentum flux ρuu + ρc_s²I. They also
check that mass is conserved in a closed box and momentum on a torus, both to 10⁻¹².

### Channel flow

A body force F drives flow between two walls 16 nodes apart. At every τ the steady profile is the exact parabola
F y(H − y)/(2ν), shifted by a constant slip. He et al. (1997) predict that slip as F(16τ² − 16τ + 1)/(24ν):

| τ | max error | measured slip | predicted slip | error left after removing the slip |
|---:|---:|---:|---:|---:|
| 0.55 | 3.9 × 10⁻³ | −7.4000 × 10⁻⁶ | −7.4000 × 10⁻⁶ | 8 × 10⁻¹² |
| 0.8 | 2.0 × 10⁻³ | −6.5000 × 10⁻⁷ | −6.5000 × 10⁻⁷ | 5 × 10⁻¹² |
| ½ + √(3/16) | 6.9 × 10⁻¹² | 7 × 10⁻¹⁶ | 0 | 4 × 10⁻¹² |
| 1.2 | 6.3 × 10⁻³ | 8.6429 × 10⁻⁷ | 8.6429 × 10⁻⁷ | 3 × 10⁻¹² |
| 1.6 | 2.1 × 10⁻² | 1.8591 × 10⁻⁶ | 1.8591 × 10⁻⁶ | 5 × 10⁻¹² |

At τ = ½ + √(3/16) the slip vanishes and the solver is exact to round-off. (Errors are relative to the centre-line
speed. Eight values of τ are in the log.)

### Viscosity

The lattice Taylor–Green vortex decays as exp(−2νk²t). The measured ν against (τ − ½)/3:

| n | τ = 0.55 | 0.6 | 0.8 | 1.0 | 1.5 |
|---:|---:|---:|---:|---:|---:|
| 32 | +2.53% | +2.47% | +1.77% | +0.30% | −2.57% |
| 64 | +0.61% | +0.60% | +0.42% | +0.06% | −1.64% |
| 128 | +0.14% | +0.13% | +0.09% | −0.00% | −0.42% |

The error falls about fourfold per doubling for τ ≤ 1. That is second order, as Chapman–Enskog says. At τ = 1.5
it falls more slowly.

### Lid-driven cavity

The cavity runs at Re = 100 until the velocity changes by less than 10⁻⁷ of the lid speed per 250 steps. Then the
centre-line u profile is compared with Ghia, Ghia & Shin's 1982 table, at all 17 of their points:

| grid | steps | max \|u − Ghia\| | rms | primary vortex centre |
|---|---:|---:|---:|---|
| 64 × 64 | 17,500 | 0.0061 | 0.0032 | (0.617, 0.727) |
| 128 × 128 | 38,000 | 0.0052 | 0.0025 | (0.613, 0.730) |

Ghia et al. put the vortex centre at (0.6172, 0.7344).

### The vortex street

Flow past a circular cylinder, periodic across the stream. The Strouhal number St = fD/U comes from the upward zero
crossings of the cross-stream velocity 4 D behind the cylinder, over the second half of each run (9 to 12 periods).
It is compared with Williamson's (1988) fit for parallel shedding, St = −3.3265/Re + 0.1816 + 1.6 × 10⁻⁴ Re. Each
row changes one thing from the first:

| D (nodes) | Re | width | upstream | τ | St | Williamson | difference |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 12 | 100 | 16 D | 12 D | 0.5288 | 0.1629 | 0.1643 | −0.9% |
| 8 | 100 | 16 D | 12 D | 0.5192 | 0.1599 | 0.1643 | −2.7% |
| 16 | 100 | 16 D | 12 D | 0.5384 | 0.1661 | 0.1643 | +1.1% |
| 12 | 100 | 8 D | 12 D | 0.5288 | 0.1725 | 0.1643 | +5.0% |
| 12 | 100 | 32 D | 12 D | 0.5288 | 0.1614 | 0.1643 | −1.8% |
| 12 | 100 | 16 D | 4.8 D | 0.5288 | 0.1748 | 0.1643 | +6.4% |
| 12 | 100 | 16 D | 24 D | 0.5288 | 0.1626 | 0.1643 | −1.0% |
| 12 | 60 | 16 D | 12 D | 0.5480 | 0.1383 | 0.1358 | +1.9% |
| 12 | 150 | 16 D | 12 D | 0.5192 | 0.1792 | 0.1834 | −2.3% |

Two set-ups raise St by 5 to 6%: crowding the cylinder (8 D across), and a fixed-velocity inflow only 4.8 D in front
of it. My first runs used both. Away from those, St is within 3% of Williamson at every resolution and Reynolds
number tried. It is not converged in resolution, though: it drifts from 0.160 to 0.166 as D goes from 8 to 16 nodes.
The −0.9% of the first row is where D = 12 happens to land, not a sign of 1% accuracy.

Drag is in the log but not claimed. The momentum-exchange drag coefficient comes out at 1.5 to 1.6, above the
unconfined value of about 1.35, and it moves with the set-up more than St does. It has not been checked against a
case with a known answer.

## The page

- **Plate 1, the ink tank.** Stable fluids on a 64, 96 or 128 grid, in a box or on a torus. Drag to stir and drop
  one of three dyes (fluorescein, rhodamine, methylene blue). You can also start from:
  - a Kelvin–Helmholtz double shear layer;
  - three vortices, two of which merge;
  - the Taylor–Green vortex.

  Views: ink, vorticity or speed. The readout shows the spectral divergence after every step (about 10⁻¹⁴), the
  energy, the Courant number and the Python time per step: about 24 ms at 128 × 128 in Pyodide.
- **Plate 2, the wind tunnel.** Lattice Boltzmann on 256 × 96 nodes, with a cylinder, square, flat plate, NACA 0012
  at 12°, or obstacles you paint. Re runs from 20 to 160. Smoke enters from a rake at the inlet and is carried
  semi-Lagrangian by the lattice velocity. Python times the shedding from a probe and shows St live, next to
  Williamson's value for cylinders. This tunnel's cylinder is 16 nodes across with 6 D of width, so it is crowded:
  expect St a few percent high.
- **Below.** Figures and tables of everything above, read from `data/web/metrics.json`.

The look is borrowed from Van Dyke's *An Album of Fluid Motion*: dark photographic plates with numbered captions,
on book paper.

## Sources

- J. Stam, "Stable Fluids", SIGGRAPH 1999; "A Simple Fluid Solver based on the FFT", Journal of Graphics Tools 6, 2001.
- A. Selle, R. Fedkiw, B. Kim, Y. Liu, J. Rossignac, "An Unconditionally Stable MacCormack Method", J. Sci. Comput. 35, 2008.
- R. Fedkiw, J. Stam, H. W. Jensen, "Visual Simulation of Smoke", SIGGRAPH 2001.
- Y. H. Qian, D. d'Humières, P. Lallemand, "Lattice BGK Models for Navier–Stokes Equation", Europhys. Lett. 17, 1992.
- X. He, Q. Zou, L.-S. Luo, M. Dembo, "Analytic Solutions of Simple Flows and Analysis of Nonslip Boundary Conditions
  for the Lattice Boltzmann BGK Model", J. Stat. Phys. 87, 1997.
- Z. Guo, C. Zheng, B. Shi, "Discrete Lattice Effects on the Forcing Term in the Lattice Boltzmann Method", Phys. Rev. E 65, 2002.
- U. Ghia, K. N. Ghia, C. T. Shin, "High-Re Solutions for Incompressible Flow Using the Navier–Stokes Equations and a
  Multigrid Method", J. Comput. Phys. 48, 1982.
- C. H. K. Williamson, "Defining a Universal and Continuous Strouhal–Reynolds Number Relationship for the Laminar
  Vortex Shedding of a Circular Cylinder", Phys. Fluids 31, 1988.
- M. Van Dyke, *An Album of Fluid Motion*, Parabolic Press, 1982.
