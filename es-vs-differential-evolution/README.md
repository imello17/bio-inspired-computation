# Evolution strategy vs differential evolution on 20-D Rosenbrock

**Question.** The minimum of the Rosenbrock function lies at the end of a long,
curved, narrow valley. Following it takes coordinated steps across neighbouring
coordinates. Does a self-adaptive evolution strategy, which learns one step size
per coordinate but never recombines, keep up with differential evolution, whose
steps are difference vectors taken from the population? The comparison uses the
same number of objective evaluations for both.

`f(x) = Σ [100 (x_{i+1} − x_i²)² + (1 − x_i)²]`, n = 20, x ∈ [−2, 2]^20, minimum
f(1, …, 1) = 0.

## Methods

- **ES**, written from scratch: (μ, λ) = (20, 140) with comma selection (parents are
  discarded every generation). Each individual carries a per-coordinate step size σ,
  mutated log-normally with τ = 1/√(2n) and τ′ = 1/√(2√n) before it is used to
  mutate x. There is no recombination. 500 generations = **70,000 evaluations**.
- **Differential evolution (DE)**: `scipy.optimize.differential_evolution` with
  defaults (`best1bin`, mutation dithered in [0.5, 1), crossover rate 0.7), 400 vectors
  (popsize 20 per dimension), `tol=0`, `polish=False`. DE uses greedy one-to-one
  replacement: a trial vector replaces its target only if it is at least as good.

**Budgets.** The first write-up ran both methods for 500 generations, which gave DE
200,400 evaluations against the ES's 70,000, about 2.9× more. Here DE is
stopped at **70,000 evaluations** (400 initial + 174 iterations × 400) for the
comparison. The 500-iteration DE run is kept as a reference. 30 seeds (`13 × i`,
i = 0..29); the first five reproduce the original runs exactly.

## Run

```sh
pip install -r requirements.txt
python es_vs_de.py      # about 30 minutes (the 200k-evaluation DE reference dominates)
```

## Results (30 seeds, final best objective, lower is better)

| Method | Evaluations | Median | IQR | [q25, q75] |
|---|---:|---:|---:|---|
| ES | 70,000 | 15.94 | 4.23 | [14.73, 18.96] |
| DE | 70,000 | 12.47 | 1.02 | [11.96, 12.98] |
| DE (original budget, reference) | 200,400 | 0.99 | 0.66 | [0.76, 1.42] |

Wilcoxon rank-sum test, ES vs DE at 70,000 evaluations: p = 1.9 × 10⁻⁶ (DE lower).

At the same budget DE is still better, but the gap is far smaller than the first
write-up suggested. Its 20× gap in means (28.9 vs 1.42) came mostly from giving DE
2.9× more evaluations. With the same budget the medians differ by about 1.3× (15.9 vs 12.5).
The convergence curves also change the story: the ES descends **faster** for the
first 22,000 evaluations (median best 62.4 vs 135.0 at 10,000), the medians stay
close from 22,000 to 31,000, and DE stays ahead from 31,000 on, once the ES slows inside
the valley. The ES is also much less reliable. 5 of 30 runs stall between 62 and
78, while one run reaches 0.99. That spread fits comma selection, which can lose a
good parent, and per-coordinate step sizes, which can't align with a diagonal valley.
Neither method reaches the minimum within 70,000 evaluations.

## Outputs

- `results/runs.csv`: every run (method, seed, evaluations, final value)
- `results/summary.csv`: median, IQR, mean and std per method
- `results/tests.csv`: rank-sum tests
- `results/convergence.csv`: median and IQR of best-so-far every 1,000 evaluations
- `figures/convergence.png`: best objective vs evaluations at the equal budget (median, IQR band)
- `figures/final_values.png`: final value of every seed
- `figures/rosenbrock_landscape.png`: the 2-D Rosenbrock valley
