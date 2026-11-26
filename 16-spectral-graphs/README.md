# Spectral graph theory and PageRank

A graph library in Python and NumPy that reads structure off eigenvalues and eigenvectors:

- a sparse graph type on compressed sparse rows, loading four real networks (Zachary's karate club, an email
  network, political blogs, and a 4,604-article Wikipedia link graph);
- PageRank by power iteration with damping and explicit handling of pages with no links, a proof that it
  converges, and the measured rate compared with |λ₂| computed independently by Arnoldi;
- the smallest Laplacian eigenvectors by my own Lanczos (with full reorthogonalization) and by inverse iteration
  with conjugate gradients, both checked against SciPy's `eigsh`;
- spectral clustering with the Fiedler vector and with k-means on several eigenvectors, scored against the known
  groups and compared with modularity methods (Newman's leading eigenvector, Louvain);
- a check of the Cheeger inequality on 360 random graphs whose best cut is found by trying every subset;
- the stretch goal: personalized PageRank (random walks with restart) by power iteration, Monte Carlo and the
  Andersen–Chung–Lang push method, with local clusters around a single article.

Open the demo by serving the repository root (`python3 serve.py`) and going to
<http://127.0.0.1:8765/16-spectral-graphs/web/>. Everything on the page is computed by this package, running in
the browser with Pyodide. It draws each graph as a Chladni plate: an eigenvector is a vibration mode, vertices are
gold where it is positive and blue where it is negative, and sand collects where an edge crosses zero.

```
spectral/
  graph.py     CSR graph: products with A and Aᵀ, Laplacians, components, strongly connected components,
               subgraphs, the four datasets, and generators (Erdős–Rényi, block model, random regular, ...)
  pagerank.py  power iteration with teleport or leaking dangling pages, closed classes and their periods,
               Arnoldi for λ₂ of the Google matrix, the measured rate
  eigen.py     Lanczos, Arnoldi, conjugate gradients, block inverse iteration, power iteration
  cluster.py   k-means++, regularized Laplacians, Fiedler split and sweep cut, Ng–Jordan–Weiss, modularity,
               Newman's leading eigenvector, Louvain, Hungarian matching, adjusted Rand index, NMI
  cheeger.py   exact conductance by enumerating subsets, the bound check
  ppr.py       personalized PageRank three ways, local clusters
scripts/prepare_data.py   builds data/graphs.npz from the sources in data/ATTRIBUTION.md
scripts/analyze.py        every number below; writes results/ and data/web/metrics.json
tests/                    58 tests
web/                      the page and its Python bridge
```

`python3 -m pytest -q tests` runs the tests in about 5 seconds. `python3 scripts/analyze.py` reproduces every
table in about 30 seconds. networkx and SciPy are used only to load the karate club and in tests and checks.

## The data

| Network | Vertices | Links | Dangling | Largest component | Known groups |
|---|---:|---:|---:|---|---:|
| Karate club | 34 | 78 | 0 | all of it | 2 (the clubs after the split) |
| Email, EU research institution | 1,005 | 24,929 | 181 | 986 vertices, 16,064 edges | 42 departments |
| Political blogs, 2004 | 1,490 | 19,022 | 426 | 1,222 vertices, 16,714 edges | 2 (liberal, conservative) |
| Wikipedia (Wikispeedia) | 4,604 | 119,772 | 17 | 4,589 vertices, 106,534 edges | 15 subjects |

PageRank runs on the directed graphs. Everything that needs a Laplacian uses the largest connected component of
the undirected graph, with repeated links counted once.

## PageRank

A reader on page i follows one of its links at random with probability α and otherwise jumps to a page drawn from
a distribution v (uniform by default). With S the row-stochastic link matrix, one step is

```
x ← α Sᵀ x + (1 − α) v
```

and PageRank π is the fixed point. A page with no outgoing links has a zero row in the raw link matrix, so it has to
be dealt with explicitly. The library replaces those rows with a distribution w (default v, so the reader jumps
anywhere), or with `dangling='leak'` it leaves them at zero and lets the probability disappear.

Convergence. Write G = αS + (1 − α)1vᵀ. For any two distributions x and y, the teleport part sends them to the same
vector, so ‖Gᵀx − Gᵀy‖₁ = α‖Sᵀ(x − y)‖₁ ≤ α‖x − y‖₁, because a column-stochastic matrix doesn't increase the L1
norm. So Gᵀ is a contraction with constant α on the probability simplex, the Banach fixed-point theorem gives a
unique π, and from any start ‖x_k − π‖₁ ≤ α^k ‖x₀ − π‖₁ ≤ 2α^k.

That is the worst case. The actual rate is the second largest eigenvalue of G in absolute value. Haveliwala and
Kamvar showed λ₂(G) = α λ₂(S), and that |λ₂(G)| = α exactly when S has at least two closed classes (sets of pages
with no links out). I found one more case on the blogs: a single closed class that is periodic also does it, since a
cycle of period d gives S the eigenvalues that are d-th roots of unity.

| Network | Iterations to 1e-12 | Measured rate | \|λ₂(G)\| by Arnoldi | Closed classes |
|---|---:|---:|---:|---|
| Karate club | 83 | 0.7301 | 0.7376 | the whole graph, aperiodic |
| Email | 63 | 0.6637 | 0.6675 | none |
| Political blogs | 148 | 0.8486 | 0.8500 | one, size 2, period 2 |
| Wikipedia | 62 | 0.6467 | 0.6498 | none |

The measured rate is the geometric mean of the error ratios after the first few steps, with the error taken
against a solve to machine precision. All four PageRank vectors agree with networkx to 1e-11. On the blogs,
moorewatch.com and right-thinking.com link only to each other. A reader who reaches them alternates between the
two until a teleport, which gives S an eigenvalue of −1 and G an eigenvalue of exactly −0.85; Arnoldi returns
−0.8500000000000046.

![PageRank convergence](results/pagerank.png)

On Wikipedia, sweeping α from 0.5 to 0.99 shows the rate following α·λ₂(S) and staying far below α (right panel):
at α = 0.99 the measured rate is 0.755 against Arnoldi's 0.757.

Leaking. With `dangling='leak'` the total probability drops below one (to 0.755 on the email network and 0.536 on
the blogs at α = 0.85). After renormalizing, the result equals the teleport version exactly when w = v; the tests
check this to 1e-12, and it is a short theorem: leaking scales every iterate by the same factor as teleporting
along v would. It still converges more slowly, at α times the spectral radius of the leaking link matrix (0.947 at
α = 0.95 on Wikipedia, against 0.726 for teleporting).

## Eigenvectors without forming the matrix

Everything below needs the smallest few eigenvalues of the normalized Laplacian 𝓛 = I − D^-1/2 A D^-1/2, and the
library only ever multiplies by it.

Lanczos builds an orthonormal basis of the Krylov space span{q, Mq, M²q, …}, in which M is tridiagonal. The
eigenvalues of that small tridiagonal matrix converge to the extreme eigenvalues of M first. In floating point, the
basis loses orthogonality as soon as a Ritz value converges and copies of it appear (Paige's analysis), so every new
vector is orthogonalized against all earlier ones, twice ("twice is enough", Kahan and Parlett). A pair is accepted
when its residual |β_j s_j| is below the tolerance, which costs nothing extra to compute.

Inverse iteration solves 𝓛 x = b by conjugate gradients, with the known null vector D^1/2 1 projected out so the
system is solvable, on a block of k + 4 vectors (the extra four make the k wanted ones converge faster).

| Network | Vertices | Lanczos steps | Largest difference from `eigsh` | Inverse iteration, matrix products |
|---|---:|---:|---:|---:|
| Karate club | 34 | 25 | 1.0e-15 | 6,795 |
| Email | 986 | 65 | 5.0e-16 | 8,289 |
| Political blogs | 1,222 | 65 | 3.3e-16 | 8,001 |
| Wikipedia | 4,589 | 70 | 1.2e-15 | 9,981 |

Both methods find the six smallest eigenvalues to machine precision. Lanczos needs about 100 times fewer matrix
products, because the small eigenvalues of 𝓛 are packed close together (0.229, 0.276, 0.317 on Wikipedia) and
inverse iteration converges at the ratio of neighbouring eigenvalues. On Wikipedia my Lanczos took 0.08 s against
3.5 s for `eigsh` in shift-invert mode, which factorizes the matrix first.

![Lanczos](results/lanczos.png)

## Spectral clustering

Two groups: the Fiedler vector (the eigenvector of λ₂) of the random-walk Laplacian, split by sign or by the best
sweep cut. More groups: the Ng–Jordan–Weiss method, which takes k eigenvectors of 𝓛, normalizes each row to unit
length and runs k-means++ ten times. Accuracy is the share of vertices in the right group after matching found
groups to true ones with the Hungarian algorithm.

| Network | Method | Groups | Accuracy | Adjusted Rand | NMI | Modularity |
|---|---|---:|---:|---:|---:|---:|
| Karate club | Fiedler sweep | 2 | 97.1% | 0.882 | 0.837 | 0.371 |
| Karate club | Fiedler sign | 2 | 94.1% | 0.772 | 0.732 | 0.360 |
| Karate club | Louvain | 4 | 61.8% | 0.392 | 0.516 | 0.419 |
| Karate club | known groups | 2 | | | | 0.358 |
| Political blogs | Fiedler sign | 2 | 50.4% | −0.001 | 0.006 | 0.007 |
| Political blogs | Fiedler sign, τ = 1 | 2 | 95.6% | 0.831 | 0.746 | 0.425 |
| Political blogs | Newman eigenvector | 2 | 94.2% | 0.781 | 0.693 | 0.424 |
| Political blogs | Louvain | 11 | 91.2% | 0.768 | 0.642 | 0.427 |
| Political blogs | known groups | 2 | | | | 0.405 |
| Email | NJW, k = 42 | 42 | 53.5% | 0.411 | 0.699 | 0.251 |
| Email | Louvain | 7 | 40.3% | 0.277 | 0.585 | 0.415 |
| Email | known groups | 42 | | | | 0.288 |

On the karate club, the sweep cut puts 33 of the 34 members with the club they joined; the exception is member 9,
who had more friends in the officer's club but went with Mr. Hi. Zachary's own account says he did so to finish
his black belt, a few weeks from his exam.

The plain Fiedler vector fails on the blogs. Its sign puts 58 blogs on one side and 1,164 on the other: the 58 hang
off the rest by one or two links, and a vector concentrated on them has a smaller Rayleigh quotient than any
political split. This is a known weakness of spectral methods on sparse graphs with many low-degree vertices. Qin
and Rohe's regularization adds τ/n to every entry of the adjacency matrix, a weak link between every pair, and the
loose ends stop being cheap to cut off. Any τ from 0.1 to 5 gives between 94% and 96%; at τ equal to the average
degree (27.4), the value often suggested, accuracy drops to 87% because the added links start to swamp the real
ones.

The modularity methods beat the known groups on modularity on every network (Louvain reaches 0.415 on the email
network against 0.288 for the departments) while matching them less well. Modularity rewards a few large dense
groups, and the 42 departments include many with a handful of members. NJW, told k = 42, recovers more of them.

## The Cheeger inequality

The conductance of a set S is φ(S) = cut(S) / min(vol S, vol S̄), where the volume is the sum of degrees, and φ(G) is
the smallest conductance over all sets. Cheeger's inequality for graphs says

```
λ₂ / 2 ≤ φ(G) ≤ √(2 λ₂)
```

with λ₂ the second eigenvalue of 𝓛. The proof of the upper bound sorts the vertices by the Fiedler vector of the
random-walk Laplacian and shows that some prefix has conductance at most √(2λ₂). The library computes every prefix
conductance in O(m) at once: when a vertex joins the set, its edges into the set stop being cut and its other edges
start being cut.

To check the bounds against the true φ(G), `exact_conductance` enumerates all 2^(n−1) − 1 nonempty sets up to
complement, with vectorized bitmask arithmetic, for graphs of up to 24 vertices. Over 360 random graphs of 10 to 18
vertices (Erdős–Rényi, random 3-regular, and two-block models), both bounds held every time. The sweep cut was the
exact best cut in 77% of them and never more than 1.5 times worse.

![Cheeger check](results/cheeger.png)

The lower bound is tight on the 4-dimensional hypercube (λ₂ = 0.5, φ = 0.25) and on K₁₆. Random graphs sit much
nearer the lower bound than the upper one. The upper bound is the loose one in practice. Even the 16-vertex path, the standard
example where the square root is needed, has φ = 0.067 against √(2λ₂) = 0.209.

## Personalized PageRank

Teleporting always to one seed s turns PageRank into a measure of closeness to s. Three ways to compute it:

- Power iteration, as above with v = e_s. Exact, but each step touches the whole graph.
- Monte Carlo: walks that stop with probability 1 − α at each step, counting where they end, vectorized so that
  all walks advance together. The L1 error falls like one over the square root of the number of walks.
- Push (Andersen, Chung and Lang): keep an estimate p and a residual r, starting with r = e_s. Pushing u moves
  (1 − α) r_u into p_u and spreads α r_u over u's neighbours. The invariant p_s = p + Σ_u r_u p_u holds
  throughout. Stopping once every r_u < ε d_u gives 0 ≤ p_s(v) − p(v) ≤ ε d_v for every v, by the symmetry
  d_u p_u(v) = d_v p_v(u) of undirected graphs. Each push removes at least (1 − α) ε d_u of residual, so the total
  work Σ d_u is at most 1 / ((1 − α) ε), whatever the size of the graph.

![Personalized PageRank](results/ppr.png)

On the email network, the tests and the analysis confirm both error bounds and the work bound at every ε from 1e-2
to 1e-7. Push needs about ten times less work than Monte Carlo for the same accuracy once ε is small enough to
reach the whole component.

Sorting the pushed vertices by p(v)/d_v and taking the best sweep cut gives a local cluster. From 100 random seeds
on the political blogs, the median cluster has 564 blogs, conductance 0.095, and 95.9% of its members share the
seed's politics. On Wikipedia, with ε = 1e-4 and at most 40 articles, push touches about 1,100 of the 4,589 articles,
and its work (about 3,000) is under 2% of one power-iteration step. 55% of cluster members share the seed's subject,
against 14% for random pairs:

- Jazz: Ragtime, Billie Holiday, Bluegrass music, Louis Jordan, Miles Davis, Drum and bass.
- Volcano: Paricutín, Kīlauea, Cotopaxi, Mount Unzen, Sakurajima, Iceland hotspot.
- Isaac Newton: Principia, John Flamsteed, Edmond Halley, Luminiferous aether, Aberration of light.
- Penguin: Emperor Penguin, Gentoo penguin, Great Auk, and also GNU Linux naming controversy, Linus Torvalds and
  Richard Stallman, because Tux the penguin links them.

These clusters still have conductance around 0.8, since Wikipedia articles link widely; random sets of the same size
have conductance near 0.99.

## The web page

Six plates, each computed live in Pyodide:

1. The karate club as a vibrating plate. A slider steps through all 34 modes, with nodal domains counted and
   compared with Courant's bound, the spectrum drawn underneath, and the Fiedler split compared with the real one.
   You can draw your own graph and watch its modes change.
2. PageRank on Wikipedia with a damping slider and a teleport or leak switch, the convergence curve against 2α^k
   and |λ₂|, and the top pages.
3. Lanczos on the email network, step by step, with Ritz values settling onto the true eigenvalues.
4. The political blogs placed by eigenvectors 2 and 3, with a τ slider for the regularization.
5. A small random graph with its exact best cut and its sweep cut, placed on the Cheeger bounds, over the scatter of
   all 360 checked graphs.
6. Wikipedia neighbourhoods by push for any article, and the karate club with exact, Monte Carlo and push scores
   from any member.

Graphs are laid out by stress majorization: vertices are placed so that straight-line distances match
shortest-path distances, starting from classical multidimensional scaling.

## Limitations

- Exact conductance is limited to about 24 vertices, so the Cheeger check says nothing directly about large graphs.
- Lanczos keeps the whole basis for full reorthogonalization. That is fine for the 80 steps used here; a graph with
  millions of vertices would need restarts or selective reorthogonalization.
- The Wikipedia graph is the 4,604-article Wikispeedia selection from 2007, chosen for school use, so its link
  structure is denser and more topical than full Wikipedia.

## Bugs worth remembering

- The blogs file contains duplicate edges, which networkx's GML reader rejects and a naive loader counts as weight
  2. The loader parses the file directly and keeps each link once.
- My first test for leaking expected the renormalized result to differ from teleporting. It is equal when w = v,
  provably; the test now checks the equality and a separate one checks w ≠ v.
- I expected |λ₂| = α only with two or more closed classes, as in the paper, and the blogs had one. The period-2
  cycle explained it, and `closed_classes` now reports periods.
- The plain Fiedler vector on the blogs looked like a clustering bug and was the localization described above.
- The first local clusters on the blogs were near-complements of the seed's side, with the same conductance as the
  set I wanted. The sweep now stops at half the total volume.
- Push with ε = 1e-6 on Wikipedia touched the whole graph and stopped being local. ε = 1e-4 keeps it to about a
  quarter of the articles with better clusters.

## References

- Daniel Spielman, *Spectral and Algebraic Graph Theory*, lecture notes (Yale, 2019).
- Sergey Brin and Lawrence Page, "The anatomy of a large-scale hypertextual web search engine", 1998.
- Taher Haveliwala and Sepandar Kamvar, "The second eigenvalue of the Google matrix", Stanford tech report, 2003.
- Amy Langville and Carl Meyer, *Google's PageRank and Beyond*, 2006.
- Beresford Parlett, *The Symmetric Eigenvalue Problem*, 1998 (Lanczos, and Kahan's "twice is enough").
- Andrew Ng, Michael Jordan and Yair Weiss, "On spectral clustering: analysis and an algorithm", NIPS 2001.
- Tai Qin and Karl Rohe, "Regularized spectral clustering under the degree-corrected stochastic blockmodel",
  NIPS 2013.
- Mark Newman, "Modularity and community structure in networks", PNAS 2006.
- Vincent Blondel, Jean-Loup Guillaume, Renaud Lambiotte and Etienne Lefebvre, "Fast unfolding of communities in
  large networks", 2008.
- Reid Andersen, Fan Chung and Kevin Lang, "Local graph partitioning using PageRank vectors", FOCS 2006.
- E. Brian Davies, Graham Gladwell, Josef Leydold and Peter Stadler, "Discrete nodal domain theorems", 2001.
- Datasets: see data/ATTRIBUTION.md.
