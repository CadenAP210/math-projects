# Cochonnet: a bluffing game against a Nash equilibrium

An original two-player betting game, and an AI that plays it with a Nash equilibrium strategy computed by
counterfactual regret minimization (CFR). The page `web/index.html` runs everything in the browser through
Pyodide: the AI's choices, the explanation after each hand, the price of your habits, and live training runs.

```
python3 scripts/analyze.py        # every number below → results/metrics.json, results/analyze.log (about 2 min)
python3 -m pytest tests           # 28 tests
python3 ../serve.py               # then open http://127.0.0.1:8765/06-bluffing-game/web/
```

This project replaces the portfolio plan's self-balancing robot, which needed hardware.

## The game

Thirteen cards numbered 1 to 13, one of each. Both players ante 1 chip and get one card face down. There's a
round of limit betting (bets of 2, one raise allowed). Then a third card, the jack, is turned face up, and
there's a second round (bets of 4). At showdown the card closer to the jack wins the pot, and equally close
cards split it. The name comes from pétanque, where the *cochonnet* is the small ball everyone throws at.

What makes it a bluffing game is that nobody knows how good their hand is until the jack lands. A 7 is the
best card before the jack and can be the worst after it. Each player has 2,379 information sets (own card,
betting so far, and the jack once it shows), 4,758 in all.

## Solving it

`bluff/game.py` builds the betting tree once. It's the same for every deal: 90 nodes, 36 of them decisions.
`bluff/cfr.py` runs CFR on whole ranges. At each decision node one array row per card holds the strategy for
every information set at once, with an extra axis for the 13 possible jacks after the jack, so a full pass
over the game is a few dozen NumPy operations. Card removal (the two secret cards and the jack are all
different) is a validity mask at the terminals. Three variants:

- vanilla CFR (Zinkevich and others, 2007);
- CFR+, with regrets floored at zero, alternating updates and linear averaging (Tammelin, 2014);
- discounted CFR with α = 1.5, β = 0, γ = 2 (Brown and Sandholm, 2019).

The quality measure is exploitability: the average, over the two seats, of what an exact best response
(computed by the same range walk with a max at the responder's nodes) wins against the strategy. It's zero only
at an equilibrium.

| 13-card game | iterations | exploitability (chips per hand) | time (CPython) |
|---|---:|---:|---:|
| vanilla CFR | 10,000 | 5.2 × 10⁻³ | 8 s |
| CFR+ | 10,000 | 3.3 × 10⁻⁶ | 16 s |
| discounted CFR | 10,000 | 3.6 × 10⁻⁶ | 17 s |
| discounted CFR (the AI) | 30,000 | 1.2 × 10⁻⁶ | 50 s |

In the browser, 2,000 iterations of discounted CFR take about 6 s and reach 3 × 10⁻⁵.

The game favours the second player: the first to act loses 0.1373 chips per hand at equilibrium. The page
alternates seats, so over two hands a perfect player breaks even.

## Checking it

- **Kuhn poker.** The same code with a 3-card deck, one round and one bet solves Kuhn poker. The value comes out
  at −1/18 for the first player, and the strategy lands in Kuhn's one-parameter family of equilibria (bet the
  king three times as often as you bluff the jack, call with the queen a third of the time).
- **Brute force.** The vectorized walk matches a plain card-by-card enumeration of every deal to 10⁻¹², and so
  does the best response. The best response also beats 20 random strategies.
- **A linear program.** `bluff/seqform.py` builds the sequence-form LP of Koller, Megiddo and von Stengel (1996)
  from the same tree, an entirely different way to find an equilibrium. HiGHS solves it for decks of 4 to 13
  cards (5,552 sequences per player at 13), and CFR agrees every time, within its exploitability. At 13
  cards the LP gives −0.13731867 and CFR −0.13731867.
- **My own LP solver.** Project 15's interior-point method matches HiGHS to 10⁻⁸ on 4 and 5 cards. Two fixes were
  needed. Splitting the free dual variables into q⁺ − q⁻ left a direction the method drifted along, so q is
  shifted by a bound instead. The information sets where a player would hold the jack's own card can't happen,
  and leaving them in added zero-payoff columns. From 6 cards on, it still stalls on these heavily degenerate
  LPs. A loose tolerance gets 6 cards through and 7 still fails, so I report the small cases only.
- **Symmetry.** Distance to the jack doesn't care about direction, so card c with jack m is the same hand as
  card 14 − c with jack 14 − m. Nothing in the code knows this. Each card's value comes out symmetric, and the
  mirrored strategy is just as unexploitable. The strategies themselves stay exactly symmetric for about 20
  iterations. After that, rounding noise grows at information sets where a hand is truly indifferent, which is
  harmless because any mix there is an equilibrium.

## Why it bluffs

At an equilibrium, any hand that mixes between actions must expect the same chips from each of them, or it
would drop the worse one. Over the 813 mixed spots that come up in at least 1 hand in 10,000, the largest gap
between a hand's mixed actions is 1.5 × 10⁻⁴ chips, and the reach-weighted average gap is 2.7 × 10⁻⁶. Bluffs are
the bad hands where betting and giving up are worth exactly the same.

The textbook pot-odds rule says that in a bet of b into a pot p, a share b / (p + 2b) of an unexploitable
bettor's bets are bluffs, and a bluff gets called p / (p + b) of the time. That rule is derived for hands that
are either sure winners or sure losers, which these aren't. I call a bet a bluff when it loses more often than
it wins against the hands that call. Measured in every second-round spot where a player can open the betting:

| spot (pot) | bets | bluff share | pot odds | bluff gets called | pot odds |
|---|---:|---:|---:|---:|---:|
| check, check / first (2) | 17% | 0.353 | 0.400 | 0.308 | 0.333 |
| check, check / check (2) | 32% | 0.397 | 0.400 | 0.333 | 0.333 |
| bet, call / first (6) | 16% | 0.301 | 0.286 | 0.523 | 0.600 |
| bet, call / check (6) | 49% | 0.303 | 0.286 | 0.584 | 0.600 |
| bet, raise, call / first (10) | 30% | 0.248 | 0.222 | 0.705 | 0.714 |
| bet, raise, call / check (10) | 56% | 0.224 | 0.222 | 0.619 | 0.714 |

(The other four spots, after check-bet-call and check-bet-raise-call, are in `results/analyze.log`.) The bluff
shares follow the rule closely. The calling frequencies come out lower. The rule assumes the alternative to a
bluff is giving up the pot, but here a weak hand that checks still wins some showdowns, so a bluff only has to
match that. The caller can fold a little more than p / (p + b) and the bluffs still break even, which the
indifference measurement above confirms. Counting only the bluffs that mix, several spots land on the rule
exactly (0.333, 0.594, 0.600, 0.705 and 0.713 against 0.333, 0.600, 0.600, 0.714 and 0.714). Overall the AI
opens the second-round betting 34% of the times it can, and 29% of those bets are bluffs.

Bluffing in this game is defensive. Four habits, each written as a strategy for one seat and scored exactly
(chips per hand, averaged over both seats):

| habit | equilibrium AI wins | best response wins |
|---|---:|---:|
| calling station: never folds, never bets | +0.42 | +1.34 |
| maniac: bets and raises whenever allowed | +0.58 | +2.02 |
| scared of raises: folds to every raise | +0.43 | +2.95 |
| never bluffs after the jack | +0.02 | +0.32 |

A player who never bluffs loses almost nothing to the equilibrium AI, which doesn't try to exploit anyone. An
opponent who notices simply folds to every bet and takes 0.32 chips a hand.

## The page

You play alternating seats against the AI. After each hand both cards are turned over and every decision is
explained. For each of the AI's choices the page shows its card, how often it plays each action, what each action
is worth to that card, whether a bet was a bluff, and what it believed you held. For each of yours it shows the
action that was best and what the difference cost.

The stretch goal is an opponent model. It starts from three pretend observations of equilibrium play at every
information set and updates with each of your decisions. "Price my habits" then computes an exact best response
to that model and reports how much it would win from you. Further down there's a strategy explorer for every
spot and jack, live CFR training in the tab, and the LP check. In headless Chrome, Python is ready in about
3 s.

## Sources

- M. Zinkevich, M. Johanson, M. Bowling and C. Piccione, "Regret Minimization in Games with Incomplete
  Information", NIPS 2007.
- O. Tammelin, "Solving Large Imperfect Information Games Using CFR+", 2014.
- N. Brown and T. Sandholm, "Solving Imperfect-Information Games via Discounted Regret Minimization", AAAI 2019.
- D. Koller, N. Megiddo and B. von Stengel, "Efficient Computation of Equilibria for Extensive Two-Person
  Games", Games and Economic Behavior 14, 1996.
- H. W. Kuhn, "A Simplified Two-Person Poker", Contributions to the Theory of Games I, 1950.
- HiGHS, through SciPy's `linprog`, is used only as a check.
