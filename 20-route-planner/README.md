# Key West, routed

A navigation engine for Key West, built from raw OpenStreetMap data with no routing library:

- a turn-aware road graph, with one-way streets, banned turns, and restrictions that span several junctions;
- Dijkstra, A*, bidirectional Dijkstra and contraction hierarchies, all four returning the same travel time on
  every one of 1,300 benchmark trips;
- multi-stop trips solved exactly by Held–Karp up to 15 stops, with 2-opt and Or-opt beyond;
- the stretch goal: car, bike and walking profiles, and routing around streets closed by flooding. Water levels
  come from USGS ground heights, NOAA flood thresholds, and the next year of high tides predicted by
  [project 19's harmonic model](../19-tide-predictor).

![The same trip across Miami, searched four ways](results/search_spaces.png)

*The same long trip across Miami (52,644 road segments). Coloured: every segment each search settled. Dijkstra
50,557, A\* 37,751, bidirectional 31,892, contraction hierarchy 233.*

## The graph: segments are vertices, turns are edges

Each OpenStreetMap way is split at every node that another way shares. Each direction of each piece becomes a
**state**, and an edge from state e to state f means "having driven e, you may turn onto f". The weight of that
edge is the time to drive f: its length over its speed limit, or over a default for its class of road when no
`maxspeed` tag is given. A bare `maxspeed` number is km/h, as OSM defines it.

The obvious design, with intersections as vertices, cannot express "no left turn from this street onto that
one". The intersection is reachable, both streets leave it, and the graph has nowhere to record
which pairs are allowed. With segments as vertices:

- **A one-way street** has only one state.
- **A banned turn** (`no_left_turn`, etc.) is a missing edge. **A mandatory turn** (`only_straight_on`) deletes
  every other edge out of the from-segment at that junction.
- **U-turns** are allowed only at dead ends, with a 20 s penalty. Pedestrians may turn round anywhere, for free.
- **A ban that spans several junctions** (a via-way restriction, such as "no U-turn across this median") bans a
  sequence of turns, not any single one. The fix is to split states. Entering the median from the forbidden
  from-segment leads to a copy of the median state that remembers how it was entered. The copy has every exit
  except the banned one. Longer via-chains build a trie of copies. Copies keep their original's geometry and
  closure level, and are never used as start states.
- Finally, only the largest strongly connected component is kept (iterative Tarjan), so every query has an answer.

A trip from intersection a to b starts on any state leaving a (cost: driving it) and ends at any state arriving
at b.

| | Key West car | bike | walk | Miami car |
|---|---:|---:|---:|---:|
| Intersections | 2,122 | 2,337 | 2,313 | 22,453 |
| States (directed segments) | 5,365 | 5,919 | 6,392 | 52,644 |
| Edges (allowed turns) | 10,679 | 11,845 | 19,656 | 103,764 |
| Turns removed by restrictions | 14 | 7 | 0 | 1,315 |
| Multi-junction bans (state splitting) | 1 | 1 | 0 | 370 |
| Road length | 211 km | 241 km | 225 km | |

Bikes follow one-way rules unless `oneway:bicycle=no` or a contraflow lane says otherwise, at 15 km/h (8 km/h
where cycling is only tolerated). Walkers ignore one-way rules and go at 5 km/h, 2 km/h on steps.

## Why the searches are right

### Dijkstra

**Invariant:** when a state u is settled (popped from the queue), its distance d(u) is the true shortest distance.

Suppose not, and let u be the first state settled with d(u) larger than the true distance δ(u). Take a true
shortest route to u, and let y be its first state that is not yet settled, with x the settled state just before
it. When x was settled its distance was exact (u is the first failure), and the edge x→y was relaxed, so
d(y) ≤ δ(x) + w(x, y) = δ(y). All weights are non-negative and y lies on a shortest route to u, so
δ(y) ≤ δ(u) < d(u). Then d(y) < d(u), and the queue would have settled y before u. That is a contradiction.

So the first time a target state is settled, its route is optimal and the search can stop. The queue is a binary
heap with lazy deletion: stale entries are skipped when popped.

### A\*

A\* settles states in order of d(u) + h(u), where h guesses the time still to go. Here
h(u) = (straight-line distance from u's end to the goal) / v_max, with v_max the fastest speed in the network.

- **Admissible:** no route is shorter than the straight line, and none is driven faster than v_max, so h never
  overestimates.
- **Consistent:** h(u) ≤ w(u, v) + h(v) for every edge. By the triangle inequality the straight line from u's end
  to the goal is at most the length of segment v plus the straight line from v's end. Dividing by v_max, the first
  term is at most v's driving time.

Consistency means the reduced weights w′(u, v) = w(u, v) − h(u) + h(v) are non-negative. A\* is exactly Dijkstra on
these weights, and every route from a given start to a given goal changes by the same constant h(goal) − h(start).
So the Dijkstra proof above carries over unchanged, and a test checks consistency on every edge of the real
graph.

Inflating h (weighted A\*) breaks consistency. Measured on 300 Key West trips:

| h × | segments settled | trips made slower | worst |
|---:|---:|---:|---:|
| 1.0 | 1,523 | 0% | 0% |
| 1.25 | 1,208 | 3% | +1.5% |
| 1.5 | 863 | 5% | +3.8% |
| 2.0 | 427 | 19% | +16.0% |
| 3.0 | 166 | 71% | +45.3% |

### Bidirectional Dijkstra

A forward search runs from the start and a backward search, on the reversed graph, runs from the goal. μ is the
best start-to-goal cost found so far through any state reached by both. The search stops when
top_forward + top_backward ≥ μ. Any route cheaper than μ would have to be cut by both frontiers at some state w
with d_f(w) + d_b(w) < μ. One of the two parts would then cost less than its own queue's top, so that state is
already settled on that side, and μ would already account for it.

### Contraction hierarchies

**Preprocessing:** order the states by importance and remove them one by one. When state v is removed, for each
pair of a neighbour u in and a neighbour w out, if u→v→w is the only shortest route from u to w among the states
still present, add a **shortcut** u→w with weight w(u,v) + w(v,w). A bounded "witness" Dijkstra from u looks for
another route at least as short. It may give up early, and then the shortcut is added anyway: an unnecessary
shortcut wastes space but is never wrong. The order is chosen greedily with lazy updates. The priority is
2 × edge difference + neighbours already contracted + level, weights picked by trying several on Key West.

**Why queries are exact.** Removing v keeps every shortest distance among the remaining states the same: a
route through v is replaced by a shortcut of equal cost, or a witness proves it unnecessary. By induction, the
final graph (original edges plus shortcuts) has the same distances. In it, a shortest route has a version that
climbs strictly upward in rank and then strictly downward. Take any route and its lowest-ranked interior
state v. When v was removed its neighbours on the route were still present, so a shortcut or a witness of no
greater cost bypasses it. Repeat until no interior state is lower than both its neighbours. So a forward search
on upward edges only, and a backward search on upward edges of the reversed graph, must meet at the peak.
Shortcuts store their middle state and are unpacked recursively into real segments.

Two refinements: **stall-on-demand** skips a state when a higher neighbour already proves its tentative distance
is too large. **Many-to-many tables** run each upward backward search once and leave "buckets" at the states
it reaches, so an n × n travel-time matrix for a trip costs 2n small searches, not n² queries.

### Benchmarks

Random pairs of intersections; all four algorithms gave identical travel times on every trip (0 mismatches of
1,300).

| | Key West: settled | ms | Miami: settled | ms |
|---|---:|---:|---:|---:|
| Dijkstra | 2,577 | 1.03 | 26,475 | 13.0 |
| A\* | 1,561 | 0.80 | 13,721 | 8.3 |
| Bidirectional | 1,882 | 1.00 | 15,412 | 9.8 |
| Contraction hierarchy | 81 | 0.19 | 204 | 1.3 |

Key West: 1,000 trips. Miami: 300. Building the hierarchy took 1.4 s for Key West (23,291 shortcuts) and 38 s
for Miami (320,621). In Miami the hierarchy settles 130 times fewer segments than Dijkstra but runs only
10 times faster: in pure Python much of a query is fixed overhead, and unpacking shortcuts into the real route
costs time too. Bidirectional search settles fewer segments than Dijkstra but barely beats it on time, since it
pays for two heaps.

![Segments settled against trip length](results/settled.png)

## Multi-stop trips

### Held–Karp

With the start fixed, let C(S, j) be the least time to leave the start, visit exactly the stops in S, and end
at j ∈ S. Then

    C({j}, j) = d(start, j)
    C(S, j)   = min over k ∈ S∖{j} of  C(S∖{j}, k) + d(k, j)

An optimal tour ending at j, after visiting S, must reach j from some last stop k. The part before j must
itself be optimal for visiting S∖{j} and ending at k, or swapping in a better one would improve the whole tour.
There are 2ⁿ subsets and n endpoints, with n choices each: O(n² 2ⁿ) time instead of (n−1)!. The table is
filled one subset size at a time with NumPy, so each layer is a single array operation. A loop adds
d(j, start) at the end; "end anywhere" doesn't. Distances come from the hierarchy's many-to-many table, and
they are asymmetric: one-way streets make d(i, j) ≠ d(j, i).

### Heuristics past 15 stops

Nearest neighbour, then local search:

- **2-opt** reverses a stretch of the tour. With asymmetric distances the reversed stretch is driven the other
  way, so its inside cost changes too. Prefix sums of the forward and backward costs make each move's change
  O(1) to evaluate.
- **Or-opt** moves a run of one to three stops elsewhere, in either direction.

Optimality gaps against exact Held–Karp on random Key West trips (40 trials per size up to 12 stops, 20 above):

| stops | nearest neighbour | + 2-opt | + 2-opt and Or-opt | optimal found | Held–Karp time |
|---:|---:|---:|---:|---:|---:|
| 5 | 3.4% | 0.13% | 0.00% | 100% | 0.1 ms |
| 8 | 7.9% | 0.64% | 0.13% | 78% | 0.4 ms |
| 10 | 9.1% | 0.93% | 0.29% | 75% | 0.7 ms |
| 12 | 10.2% | 0.84% | 0.19% | 62% | 1.6 ms |
| 15 | 10.5% | 1.14% | 0.36% | 65% | 10.7 ms |

At 20, 30 and 50 stops, 40 random restarts beat a single run by 2.3%, 0.7% and 0%. The page's "day of sights"
(12 places, back to the start) is 30 minutes and 20.2 km driving; nearest neighbour's order is 34% slower.

![Gap to the optimum by number of stops](results/tsp_gap.png)

## Flooding

### Where the water goes

Ground heights are the USGS 3DEP model, read from the AWS Terrain Tiles at zoom 15 (4.3 m cells, 3.1 million of
them around the island). The sea doesn't fill every low cell, only those it can reach. A hollow behind a ridge
stays dry until the water tops the ridge. A cell's **spill level** is the lowest sea level that wets it:

    spill(c) = max( height(c), min over neighbours n of spill(n) ),   spill = height on the border (open sea)

This is a shortest-path problem with "max" in place of "+". The priority-flood algorithm solves it exactly as
Dijkstra solves the usual one: always settle the lowest unsettled cell. The proof is the same with max for
addition, since max is also monotone. It takes 2.6 s for the whole mosaic. A test compares it against the
fixed-point iteration of the equation above.

### Which streets close

Points are sampled every few metres along each segment. A segment closes once the water at any of them is more
than **0.15 m** deep. That is the National Weather Service's "six inches of water can reach the bottom of most
passenger cars". So a segment's closure level is min over its points of max(spill, height + 0.15). Bridges never
close, and bike and walk use the same threshold.

Levels are referred to the Key West tide gauge (NOAA 8724580), whose datums put NAVD88 0.538 m above mean lower
low water.

### Routing around closures

Closing streets only removes edges, so **no trip can get faster**. Hence if the dry route uses no closed state,
it is still optimal, and the hierarchy built for the dry network can answer. Only when the dry route runs
through water does the search run again, on the graph with the closed states removed. Multi-stop tables under
flooding use one Dijkstra per stop, since the hierarchy's shortcuts may pass through closed streets. A test
checks every combination against a plain Dijkstra on the restricted graph.

### Results

| water at the gauge (m above MLLW) | closed segments | road length closed | random trips still possible | landmarks that can reach the hospital |
|---|---:|---:|---:|---:|
| Ordinary high tide (mean higher high water), 0.55 | 0 | 0% | 100% | 100% |
| NWS minor flooding, 0.89 | 10 | 0.2% | 99% | 100% |
| NWS moderate flooding, 1.04 | 23 | 0.7% | 99% | 100% |
| NWS major flooding, 1.19 | 105 | 4.0% | 96% | 100% |
| Hurricane Wilma, 24 Oct 2005 (record), 1.51 | 2,873 | 59% | 9% | 0% |

Trips are 150 random car trips. The hospital is Lower Keys Medical Center on Stock Island, reached from 19
landmarks. Between the major-flood level and Wilma there's a cliff near 1.3 m. There the sea reaches the low
ground around the airport and the salt ponds, and cuts the roads between the east of the island and Old Town.
The default trip, airport to Mallory Square, keeps its dry 9.6 minutes all the way to the major-flood level
(1.19 m) and is impossible from 1.20 m: the airport's access road is among the first streets to go under.

The highest astronomical tide in the coming year, from project 19, is 0.95 m on 25 November 2026, just above
the minor-flood threshold. Wind and pressure (storm surge) are not in a tide prediction; they come on top.

![Flood closures against water level](results/flood.png)

## Bugs worth remembering

- **Silently skipped restrictions.** The first parser ignored via-way restrictions, 393 of them in Miami, and
  routes happily made the forbidden median U-turns. State splitting now handles 370. The other 24 are
  malformed in OSM (a broken via-chain, or a from-way that doesn't touch the via) and are counted, not guessed at.
- **Sidewalks twice over.** Many Key West streets also have their sidewalks mapped as separate footways. The
  walking graph had both, so the hierarchy file hit 5.5 MB. Walkers now use the street itself and skip
  `footway=sidewalk|crossing`.
- **A 2-opt that assumed symmetry.** Reversing a stretch on one-way streets changes its inside cost, not just the
  two edges at its ends. The asymmetric delta, with forward and backward prefix sums, is now tested against
  recomputing the whole tour.
- **Land in the sea.** The terrain tiles hold coarse, noisy bathymetry offshore, which drew as a rectangle of
  low "land" around the island. The map now draws land only within 250 m of a street. This is display only: the
  closure levels use the full grid, and the open sea still floods in from its edge.

## The web page

`web/` runs everything in the browser with Pyodide: the graphs and hierarchies are loaded from `data/web/`,
and every query runs in Python, in a worker.

- **Route:** drag A and B, or choose landmarks. All four algorithms run on every trip. The map animates the
  chosen one's search, forward in yellow and backward in blue, and a table compares their settled counts and
  times. Turn-by-turn directions are included.
- **Many stops:** click to add stops, or load a 12-place day of sights. The stops are ordered exactly by
  Held–Karp, with the heuristic orders' extra time shown beside it.
- **Flooding:** a water-level slider, the NWS thresholds, and the year's highest predicted tides. The terrain
  is recoloured in the browser from each cell's spill level. Closed streets turn red, and the route
  re-solves around them.
- Car, bike and walking profiles throughout.

Run `python3 serve.py` from the repository root, then open <http://localhost:8765/20-route-planner/web/>.

## Running it

```
pip install -e ".[dev]"
python3 -m pytest              # 43 tests, about 7 s
python3 -u scripts/analyze.py  # about 8 minutes; writes results/ and data/web/
```

The OpenStreetMap extracts (`data/raw/keywest.json`, `miami.json`) came from the Overpass API on 23 November
2026, and the terrain tiles from the AWS Terrain Tiles bucket. The tide model is read from
`../19-tide-predictor`, so keep the two folders side by side.

Data: © OpenStreetMap contributors (ODbL). Heights: USGS 3DEP via AWS Terrain Tiles (Mapzen terrarium format).
Datums and flood levels: NOAA CO-OPS station 8724580 and the NWS Key West office.
