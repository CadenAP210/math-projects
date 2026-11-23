# Reinforcement learning from Bellman

The project starts from one equation:

    V*(s) = maxₐ Σ_s′ P(s′|s,a) [ R(s,a,s′) + γ V*(s′) ]

and builds every algorithm in it from scratch in NumPy:

- value iteration and policy iteration on a gridworld I designed, with the contraction proof checked numerically;
- tabular Q-learning, SARSA and expected SARSA on Sutton and Barto's cliff;
- REINFORCE with a learned baseline on CartPole, with policy networks differentiated by
  [project 01's autodiff engine](../01-autodiff-engine);
- off-policy divergence on Baird's counterexample, fixed with a target network, with the eigenvalue that explains the fix;
- the stretch goal, PPO.

Every claim below is measured over 20 random seeds, with 95% confidence bands, because a single lucky run proves
nothing in RL. Gymnasium is not used: CartPole is reimplemented from its equations of motion.

![Value iteration error against γᵏ, and the contraction ratio of 20,000 random pairs](results/contraction.png)

## The contraction, proved

Write T for the right-hand side of Bellman's equation, acting on a whole value function V. Take any two value
functions V and U, and any state s. For each action a let

    f(a) = Σ_s′ P(s′|s,a)[R + γV(s′)],     g(a) = Σ_s′ P(s′|s,a)[R + γU(s′)].

Then:

1. **A max moves by at most the largest change among its terms.** Suppose maxₐ f ≥ maxₐ g and the first max is
   at a*. Then maxₐ f − maxₐ g ≤ f(a*) − g(a*) ≤ maxₐ |f(a) − g(a)|, and symmetrically in the other case.
   So |TV(s) − TU(s)| ≤ maxₐ |f(a) − g(a)|.
2. **The rewards cancel.** f(a) − g(a) = γ Σ_s′ P(s′|s,a)(V(s′) − U(s′)).
3. **The triangle inequality bounds the sum.** |Σ P (V − U)| ≤ Σ P |V − U| ≤ (Σ_s′ P(s′|s,a)) ‖V − U‖∞.
4. **The weights sum to at most 1.** Σ_s′ P(s′|s,a) ≤ 1: it equals 1, or 0 at a terminal state.

Taking the max over s gives **‖TV − TU‖∞ ≤ γ ‖V − U‖∞**. For γ < 1, T is a contraction on the complete metric
space (ℝ^S, ‖·‖∞). Banach's fixed-point theorem then gives three things:

- **Exactly one fixed point:** there is exactly one V* with TV* = V*.
- **Convergence from anywhere:** V_{k+1} = TV_k converges to V* from any V_0.
- **A rate:** ‖V_k − V*‖∞ ≤ γᵏ ‖V_0 − V*‖∞.

The same argument also gives a stopping rule, ‖V_k − V*‖∞ ≤ γ/(1−γ) ‖V_k − V_{k−1}‖∞.

The bound is tight. If U = V + c·1 in a process that never ends, then TU = TV + γc·1 and the ratio is exactly γ.

**Checked numerically** (`contraction_ratios`). The test covered 20,000 random pairs on the hero maze with
γ = 0.9, mixing four kinds of pair:
- Gaussians over six orders of magnitude;
- heavy-tailed Cauchy differences;
- tiny perturbations of V*;
- constant shifts.

The largest ratio was **0.900000000000136**, and no pair exceeded γ beyond rounding.

**Value iteration's measured rate.** The error ratio ‖V_k − V*‖ / ‖V_{k−1} − V*‖, at the end of the run on the
hero maze with slip 0.2:

| γ | 0.5 | 0.8 | 0.9 | 0.95 | 0.99 |
|---|---:|---:|---:|---:|---:|
| exits restart the process | 0.493 | 0.796 | 0.900 | 0.950 | 0.990 |
| exits are terminal | 0.465 | 0.753 | 0.845 | 0.892 | 0.960 |

The two rows behave differently, and the difference is real:
- **When exits restart the process**, nothing ever leaves the maze. Once the greedy policy settles, the error
  evolves as e ← γ P_π e, and P_π e tends to a constant, so the ratio tends to γ exactly.
- **When exits are terminal**, probability drains out every sweep, and the error shrinks faster than γ.

**Policy iteration against value iteration.** On the same maze with γ = 0.9, policy iteration needs **15** exact
evaluations, each a linear solve, while value iteration needs **182** sweeps to reach 10⁻¹⁰.

## Cliff walking: on-policy against off-policy

The cliff is a 4 × 12 grid:
- every step costs −1;
- stepping off the cliff costs −100 and sends you back to the start;
- only the goal is terminal.

Each method below is run for 500 episodes, with ε = 0.1, α = 0.5 and γ = 1, on 20 seeds stepped together as rows
of arrays.

| | online return, last 100 episodes | 95% CI | falls per episode, last 50 |
|---|---:|---:|---:|
| Q-learning | −50.5 | ±3.3 | 0.354 |
| SARSA | −27.1 | ±2.2 | 0.047 |
| expected SARSA | −21.0 | ±1.1 | 0.035 |

![Cliff walking learning curves and visit maps](results/cliff.png)

This reproduces Sutton and Barto's Example 6.6.

- **Q-learning** bootstraps from max_a′ Q(s′, a′), so it learns the value of the greedy policy: the 13-step path
  along the edge. On at least 18 of 20 seeds its greedy path is exactly 13 steps (tested). It keeps exploring,
  though, and one random step in ten from the edge row is a fall.
- **SARSA** bootstraps from the action it actually takes next, so it learns the value of the ε-greedy policy,
  stumbles included, and keeps a row or two away.

**Policy iteration on the cliff.** Started from the long safe route (up, along the top, down), policy iteration
finds the edge path in 12 iterations. The start state's value stays at −17 for 11 of those 12 iterations and jumps
to −13 only at the end. Each improvement fixes one more column, working back from the goal, and the start is
the last to benefit. The policy improvement theorem promises the values never decrease in any state, and the
tests check that.

**One thing I didn't expect.** With constant α, 2 of 20 SARSA seeds end with a greedy policy that loops between
two squares. Their Q-values next to the cliff are still noisy after 500 episodes. So the visit map above shows
where the agents actually walked during the last 50 episodes, not a single cherry-picked greedy path.

## Policy gradients on CartPole

### The policy-gradient theorem

Let τ = (s₀, a₀, r₀, …) be a trajectory and J(θ) = E_τ[R(τ)].

**Step 1: the log-derivative trick.**

    ∇J = Σ_τ ∇p_θ(τ) R(τ) = Σ_τ p_θ(τ) ∇log p_θ(τ) R(τ) = E[∇log p_θ(τ) R(τ)].

**Step 2: the dynamics drop out.** log p_θ(τ) = log ρ(s₀) + Σ_t log π_θ(a_t|s_t) + Σ_t log P(s_{t+1}|s_t,a_t).
Only the middle sum depends on θ, so the environment's dynamics drop out. That is why this works without a model:

    ∇J = E[ Σ_t ∇log π_θ(a_t|s_t) · R(τ) ].

**Step 3: causality.** A reward r_k with k < t was paid before a_t was chosen, so given s_t, a_t does not affect
it. Its term has E[∇log π(a_t|s_t) · r_k] = E[r_k · E_{a_t}[∇log π(a_t|s_t)]], and the inner expectation is
Σ_a π ∇log π = Σ_a ∇π = ∇1 = 0. So R(τ) can be replaced by the reward-to-go G_t.

**Step 4: the baseline.** The same identity shows that subtracting any b(s_t) leaves the expectation unchanged:

    ∇J = E[ Σ_t ∇log π_θ(a_t|s_t) · (G_t − b(s_t)) ].

### Measured: the baseline keeps the mean and cuts the variance

`gradient_samples` measures this directly. It takes a partly trained policy and computes per-episode gradient
estimates on the same 400 episodes, once with b = 0 and once with the learned value network:
- **Direction:** the two mean gradients agree, with cosine similarity 0.995.
- **Variance:** the baseline cuts the total variance by a factor of **1.85**.

### Results, 20 seeds each, 200,000 environment steps

The policy and value networks are 4 → 64 → 64 tanh. Results are stochastic during training and greedy at
evaluation:

| | seeds whose final greedy policy scores ≥ 475 | mean final greedy return | median steps until the curve first reaches 475 |
|---|---:|---:|---:|
| REINFORCE + baseline | 18 / 20 | 493.6 | 40,000 |
| PPO (stretch goal) | **20 / 20** | **500.0** | 38,000 |
| PPO, bootstrapping through falls | 0 / 20 | 37.5 | 58,000 (8 seeds) |

![CartPole learning curves, 20 seeds with 95% bands](results/cartpole.png)

**PPO.** PPO maximizes E[min(ρÂ, clip(ρ, 0.8, 1.2)Â)], with ρ = π_θ(a|s)/π_old(a|s) and generalized advantage
estimates (λ = 0.95). It uses 8 environments × 128 steps per batch, 10 epochs and minibatches of 256, with Adam at
10⁻³ annealed linearly to 0.

**The gradient through the clip.** Where the clipped term is the minimum, it is constant in θ, so it contributes
nothing to the gradient. The loss is therefore −mean(m · ρ · Â), with a fixed mask m that is 1 exactly where the
unclipped term is the minimum. A test checks this masked gradient against finite differences of the true clipped
objective.

**The first PPO was worse than REINFORCE.** It used 4 epochs, 32 hidden units and a constant learning rate, and
6 of 20 seeds collapsed late in training to returns around 200. Annealing the learning rate fixed most of that,
and 10 epochs with 64 units fixed the rest. I report the tuned PPO, but the plain comparison is honest:
- **Sample efficiency:** on CartPole, PPO's advantage over a well-baselined REINFORCE is small.
- **Reliability:** its real win is that every seed ends solved.

### The pitfall: terminal states have zero future value

CartPole pays +1 every step, failure included. So a fall is bad only because the rewards stop: V(fallen) = 0.

**The bug.** `forget_termination=True` bootstraps from the value network at the fallen state, exactly as if the
episode had only hit the 500-step time limit. That removes most of the signal.
- **During training:** 8 of 20 seeds touch 475 along the way.
- **At the end:** all 20 collapse, and the final policies balance for 37.5 steps on average.

**The correct treatment.** Termination and truncation are handled differently:
- **Termination:** the future term is zero.
- **Truncation:** bootstrap from V(final state), because the pole was still up.

`CartPole.step` returns both flags, together with the final state.

## Off-policy instability, and target networks

Baird's counterexample (Sutton and Barto, Example 11.1):
- **The problem:** seven states, eight weights, all rewards zero, γ = 0.99.
- **The features:** they have rank 7, so the true answer v ≡ 0 is exactly representable.
- **The behaviour policy:** it goes to the six top states 6/7 of the time.
- **The target policy:** it always goes to state 7.

Off-policy semi-gradient TD(0) with importance ratio ρ diverges anyway. It differentiates v̂(S) but treats its
own target R + γv̂(S′) as a constant. Off-policy, that update is not the gradient of any objective.

**The fix: a target network.** Bootstrap from a frozen copy w⁻, refreshed every K updates. With w⁻ fixed, each
phase is gradient descent on a weighted least-squares fit, which converges. Averaged over the behaviour policy,
ρ turns the behaviour distribution's action weights into the target policy's.

**The exact analysis.** The expected update is linear, w ← (I − αC)w + αBw⁻. One phase of K steps is therefore
the linear map

    M_K = (I − αC)ᴷ + Σ_{j<K} (I − αC)ʲ αB,

and its spectral radius on value space decides everything (`refresh_map`):

| bootstrap from | spectral radius | median RMS error after 60,000 updates, 20 seeds |
|---|---:|---:|
| live weights | 1.0024 per update | 8.2 × 10⁶² |
| copy, refreshed every 50 | 1.016 per phase | 3.1 × 10⁷ |
| copy, refreshed every 100 | 0.980 per phase | 3.2 × 10⁻⁶ |
| copy, refreshed every 200 | 0.982 per phase | 0.17 |
| K → ∞ | 0.99000 = γ | |

![Baird's counterexample and the spectral radius of one target-network phase](results/baird.png)

What the table shows:
- **There is a threshold.** The map contracts only once **K ≥ 77**. Refreshing more often than that is almost
  the same as having no target network.
- **The limit is Banach again.** As K → ∞ the inner fit becomes exact, so one phase is exactly one Bellman step
  for the target policy. The radius tends to γ, the contraction from the first section.
- **The radius predicts the iteration.** A test checks that the predicted map matches the simulated expected
  iteration to 10⁻⁸.

**Target networks are not a cure-all.** Tsitsiklis and Van Roy's two-state example (v̂ = (w, 2w), updated only from
the first state) has features that cannot represent the target. There, the best fit to 2γw⁻ is larger than w⁻
itself, and the weights grow with a target network too:
- **Without one:** 4.8 × 10⁶ after 200 updates.
- **With one:** 205.

Baird's problem is fixed because its features are rich enough, not because target networks always work.

## Bugs worth remembering

- **Ties broken by index.** ε-greedy with `argmax` sends an untrained agent into the wall forever, since all-zero
  Q-values always pick action 0. Ties are now broken uniformly at random (tested).
- **A reward square you could farm.** In the first version of my hero maze, the small exit `+½` was an ordinary
  square with a reward. The optimal policy learned to step on and off it forever. Now every rewarded square is an
  exit.
- **The baseline that seemed to do nothing.** REINFORCE with and without the baseline learned almost identically.
  Advantage normalization already subtracts the batch mean, which is itself a constant baseline. Measuring the
  raw gradient estimator's variance showed what the baseline really does.

## The web page

`web/` runs all of this in the browser with Pyodide:

- **The maze:** value iteration animates sweep by sweep, as ink soaking back from the exits. You can repaint
  squares, change γ and slip, and watch the recorder strip track γᵏ. A mouse follows the greedy policy.
- **The contraction check:** run on whatever maze you have drawn.
- **The cliff:** two live agents learning, Q-learning above and SARSA below, against the saved 20-seed bands.
- **CartPole:** driven by the trained PPO policy, or an untrained one, with a nudge button. A second worker can
  train a fresh PPO or REINFORCE policy from scratch, and the cart switches to it as it learns.
- **Baird's counterexample:** choose a refresh interval and see it diverge or converge, next to the spectral
  radius that predicts which.

Run `python3 serve.py` from the repository root, then open <http://localhost:8765/14-reinforcement-learning/web/>.

## Running it

```
pip install -e ".[dev]"
python3 -m pytest              # 40 tests, about 15 s
python3 -u scripts/analyze.py  # about 2 minutes; writes results/ and data/results.json
```

Project 01's autodiff engine is imported from `../01-autodiff-engine`, so keep the two folders side by side.
