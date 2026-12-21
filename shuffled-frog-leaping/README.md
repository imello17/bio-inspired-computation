# Shuffled frog-leaping algorithm: memeplex structure and an equal-budget comparison

Co-authored with **Saurabh Dingwani**.

**Question.** The shuffled frog-leaping algorithm (SFLA) alternates local search inside
subpopulations (*memeplexes*) with a global reshuffle. How do the number of
memeplexes `m` and the local steps per memeplex `q` affect its search, and does
the answer still hold once every setting gets the same number of objective
evaluations? How does SFLA compare with particle swarm optimization (PSO) and a real-coded GA at that budget?

**Setup.** 10-D Sphere, Ackley and Rastrigin (all with minimum 0 at the origin),
population P = 60, maximum leap `Smax = 0.25 × (domain width)`,
m ∈ {3, 6, 12} × q ∈ {1, 4, 8}, 20 seeds per setting.

## Two experiments

1. **Fixed shuffles** (`run_fixed_shuffle.py`), the original design: every run does
   200 shuffle cycles. A cycle performs m·q local steps, and each step costs 1 to 3
   evaluations (leap toward the memeplex best; if that fails, toward the global best; if
   that fails, a random restart). Settings therefore spend very different budgets:
   between **660** (m=3, q=1) and **21,536** (m=12, q=8) evaluations per run, a 30×
   spread. The script now records the count for every run.
2. **Equal budget** (`run_equal_budget.py`): every run of every method stops after
   exactly **30,000** evaluations, initial population included. 30,000 is above
   the most any fixed-shuffle run used, so no setting gets fewer evaluations than
   before, and it equals 3,000·d. Seeds are shared across methods: for a given
   function and seed, all nine SFLA settings, PSO and the GA start from the same
   60 points.

Baselines (textbook defaults, not tuned):
- **PSO**: synchronous global-best, inertia 0.729, c1 = c2 = 1.49445, swarm of 60,
  zero initial velocity, |v| ≤ half the domain width, positions clipped.
- **GA**: population 60, binary tournament, SBX crossover (η = 15, p = 0.9), Gaussian
  mutation per gene (p = 1/d, σ = 0.1 × domain width), elitism of 1.

The refactor (one `objective(name, x)` in `benchmarks.py`, SFLA in `sfla.py`)
reproduces all 540 final values of the original script bit-for-bit.

## Run

```sh
pip install -r requirements.txt
python run_fixed_shuffle.py   # about 4 minutes on 4 cores
python run_equal_budget.py    # about 11 minutes on 4 cores; run after the first
```

## Results

Median final objective (lower is better); 20 seeds. Old = fixed 200 shuffles, with
the median evaluations that setting used; new = 30,000 evaluations for every setting.

| Function | m | q | old median | old evals | new median | new IQR |
|---|---:|---:|---:|---:|---:|---:|
| Sphere | 3 | 1 | 5.02e-02 | 660 | 3.68e-05 | 1.02e-04 |
| Sphere | 3 | 4 | 2.42e-02 | 2,516 | 2.55e-05 | 1.50e-04 |
| Sphere | 3 | 8 | 2.42e-02 | 4,987 | 6.83e-05 | 1.39e-04 |
| Sphere | 6 | 1 | 2.35e-02 | 1,278 | 5.89e-05 | 1.18e-04 |
| Sphere | 6 | 4 | 1.30e-02 | 5,050 | 1.08e-05 | 5.89e-05 |
| Sphere | 6 | 8 | 2.10e-03 | 10,083 | 3.83e-06 | 3.16e-05 |
| Sphere | 12 | 1 | 1.48e-02 | 2,574 | 2.26e-05 | 3.52e-05 |
| Sphere | 12 | 4 | 2.79e-03 | 10,262 | 2.25e-06 | 9.13e-06 |
| Sphere | 12 | 8 | 1.82e-05 | 20,434 | 5.48e-07 | 2.54e-06 |
| Ackley | 3 | 1 | 3.18 | 671 | 3.50e-02 | 5.28e-01 |
| Ackley | 3 | 4 | 2.63 | 2,539 | 6.60e-02 | 4.96e-01 |
| Ackley | 3 | 8 | 1.39 | 5,060 | 5.40e-02 | 1.15 |
| Ackley | 6 | 1 | 2.49 | 1,303 | 2.83e-02 | 1.03e-01 |
| Ackley | 6 | 4 | 1.34 | 5,092 | 2.92e-02 | 8.45e-01 |
| Ackley | 6 | 8 | 1.20 | 10,178 | 2.47e-02 | 4.82e-01 |
| Ackley | 12 | 1 | 2.14 | 2,620 | 2.96e-02 | 6.93e-02 |
| Ackley | 12 | 4 | 1.18 | 10,351 | 2.62e-02 | 1.15e-01 |
| Ackley | 12 | 8 | 1.63e-02 | 20,635 | 3.26e-03 | 1.01e-02 |
| Rastrigin | 3 | 1 | 22.6 | 899 | 4.48 | 5.25 |
| Rastrigin | 3 | 4 | 7.51 | 2,910 | 5.50 | 4.27 |
| Rastrigin | 3 | 8 | 6.16 | 5,395 | 3.98 | 6.18 |
| Rastrigin | 6 | 1 | 7.96 | 1,735 | 4.98 | 3.97 |
| Rastrigin | 6 | 4 | 6.17 | 5,514 | 4.99 | 1.99 |
| Rastrigin | 6 | 8 | 5.81 | 10,692 | 4.98 | 2.24 |
| Rastrigin | 12 | 1 | 5.56 | 3,046 | 3.98 | 1.24 |
| Rastrigin | 12 | 4 | 4.32 | 10,834 | 4.98 | 2.99 |
| Rastrigin | 12 | 8 | 3.98 | 21,254 | 4.48 | 3.23 |

**Does "larger m is better" survive an equal budget?** Only partly. With 200 fixed
shuffles, m = 12 beat m = 3 at every q on every function, but m = 12 also got about 4×
the evaluations. At 30,000 evaluations, m = 12 vs m = 3 (Wilcoxon rank-sum, Holm-adjusted over
the nine m-comparisons) is clearly better only on Sphere at q = 4 (p = 0.014) and on
Sphere and Ackley at q = 8 (p < 1e-4). At q = 1, on Ackley at q = 4, and on
Rastrigin at every q, the difference is not significant, and on Rastrigin the medians
no longer even order by m. Most of the original "larger m" effect was extra
evaluations. What remains is an advantage for many small memeplexes with deep local
search (m = 12, q = 8) on Sphere and Ackley.

**SFLA vs PSO vs GA at 30,000 evaluations** (best SFLA setting per function, picked
by median on the same seeds, so slightly favoured; Holm-adjusted over six tests):

| Function | best SFLA (m, q) | SFLA median [IQR] | PSO median [IQR] | GA median [IQR] | SFLA vs PSO | SFLA vs GA |
|---|---|---|---|---|---|---|
| Sphere | 12, 8 | 5.5e-07 [2.5e-06] | 1.9e-27 [4.3e-27] | 8.4e-05 [6.5e-05] | PSO better, p < 1e-6 | SFLA better, p < 1e-6 |
| Ackley | 12, 8 | 3.3e-03 [1.0e-02] | 4.7e-13 [5.1e-13] | 1.4e-01 [1.5e-01] | PSO better, p < 1e-6 | SFLA better, p < 1e-6 |
| Rastrigin | 3, 8 | 3.98 [6.18] | 3.98 [4.23] | 0.73 [1.05] | no difference, p = 0.07 | GA better, p < 1e-6 |

PSO beats SFLA by many orders of magnitude on Sphere and Ackley. The simple GA is
the weakest of the three there but clearly the best on Rastrigin, where 8 of its
20 runs end within 0.1 of the optimum. SFLA beats the GA on Sphere and Ackley and
ties PSO on Rastrigin, but on no function does it beat the best baseline. Caveats:
no method was tuned, and only one budget and one dimension were tested.

## Outputs

- `results/fixed_shuffle_runs.csv`, `results/fixed_shuffle_summary.csv`: fixed-shuffle runs (with evaluations used)
- `results/equal_budget_runs.csv`, `results/equal_budget_summary.csv`, `results/equal_budget_tests.csv`
- `results/old_vs_new.csv`: the table above
- `figures/fixed_shuffle_convergence.png`: best objective vs shuffle cycle, q = 4
- `figures/fixed_shuffle_heatmap.png`: log10 median final objective per (m, q), with evaluations used.
  Each panel has its own colour scale; **lighter cells are worse (higher objective)**.
- `figures/equal_budget_heatmap.png`: the same at 30,000 evaluations
- `figures/equal_budget_convergence.png`: best objective vs evaluations, best SFLA vs PSO vs GA
- `figures/equal_budget_final_values.png`: final value of every seed
- `figures/population_snapshots.png`: one 2-D Rastrigin run (m = 6, q = 4), frogs coloured by memeplex

## References

- Eusuff, M. M., & Lansey, K. E. (2003). Optimization of water distribution network design using the shuffled frog leaping algorithm. *J. Water Resources Planning and Management*, 129(3).
- Eusuff, M., Lansey, K., & Pasha, F. (2006). Shuffled frog-leaping algorithm: a memetic meta-heuristic for discrete optimization. *Engineering Optimization*, 38(2).
- Kennedy, J., & Eberhart, R. (1995). Particle swarm optimization. *Proc. ICNN*.
- Eberhart, R. C., & Shi, Y. (2000). Comparing inertia weights and constriction factors in particle swarm optimization. *Proc. CEC*.
- Deb, K., & Agrawal, R. B. (1995). Simulated binary crossover for continuous search space. *Complex Systems*, 9(2).
