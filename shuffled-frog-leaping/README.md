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
   before, and it equals 3,000·d. Each SFLA setting reuses its fixed-shuffle seeds,
   so every equal-budget run continues the matching fixed-shuffle run: the script
   checks that its first E evaluations are identical (E = what the fixed run used)
   for all 540 runs (`results/prefix_check.csv`). PSO and the GA use the seeds of
   the m = 3, q = 1 setting, so with that setting they share initial populations.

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
| Sphere | 3 | 4 | 2.42e-02 | 2,516 | 5.16e-05 | 1.48e-04 |
| Sphere | 3 | 8 | 2.42e-02 | 4,987 | 1.21e-04 | 1.66e-04 |
| Sphere | 6 | 1 | 2.35e-02 | 1,278 | 1.40e-05 | 8.81e-05 |
| Sphere | 6 | 4 | 1.30e-02 | 5,050 | 2.36e-05 | 6.65e-05 |
| Sphere | 6 | 8 | 2.10e-03 | 10,083 | 4.38e-06 | 2.09e-05 |
| Sphere | 12 | 1 | 1.48e-02 | 2,574 | 6.73e-06 | 4.19e-05 |
| Sphere | 12 | 4 | 2.79e-03 | 10,262 | 1.82e-06 | 1.70e-05 |
| Sphere | 12 | 8 | 1.82e-05 | 20,434 | 8.24e-07 | 4.52e-06 |
| Ackley | 3 | 1 | 3.18 | 671 | 3.50e-02 | 0.528 |
| Ackley | 3 | 4 | 2.63 | 2,539 | 0.152 | 1.13 |
| Ackley | 3 | 8 | 1.39 | 5,060 | 7.76e-02 | 0.73 |
| Ackley | 6 | 1 | 2.49 | 1,303 | 3.06e-02 | 0.167 |
| Ackley | 6 | 4 | 1.34 | 5,092 | 3.08e-02 | 7.99e-02 |
| Ackley | 6 | 8 | 1.2 | 10,178 | 3.06e-02 | 9.57e-02 |
| Ackley | 12 | 1 | 2.14 | 2,620 | 7.29e-02 | 0.594 |
| Ackley | 12 | 4 | 1.18 | 10,351 | 1.19e-02 | 1.98e-02 |
| Ackley | 12 | 8 | 1.63e-02 | 20,635 | 3.32e-03 | 7.91e-03 |
| Rastrigin | 3 | 1 | 22.6 | 899 | 4.48 | 5.25 |
| Rastrigin | 3 | 4 | 7.51 | 2,910 | 5.97 | 3.25 |
| Rastrigin | 3 | 8 | 6.16 | 5,395 | 5.97 | 2.01 |
| Rastrigin | 6 | 1 | 7.96 | 1,735 | 4.48 | 2.21 |
| Rastrigin | 6 | 4 | 6.17 | 5,514 | 5.48 | 2.97 |
| Rastrigin | 6 | 8 | 5.81 | 10,692 | 4.98 | 2.99 |
| Rastrigin | 12 | 1 | 5.56 | 3,046 | 3.49 | 2.98 |
| Rastrigin | 12 | 4 | 4.32 | 10,834 | 3.98 | 3.48 |
| Rastrigin | 12 | 8 | 3.98 | 21,254 | 3.98 | 2 |

Every setting's median improves or stays level with the extra evaluations, as it
must: each new run contains its old run as a prefix.

**Does "larger m is better" survive an equal budget? Partly.** With 200 fixed
shuffles, m = 12 beat m = 3 at every q on every function, but at a fixed q a
shuffle with m = 12 performs four times as many local steps, so m = 12 also got
about 4× the evaluations. At 30,000 evaluations, m = 12 vs m = 3 (Wilcoxon
rank-sum, Holm-adjusted over the nine m-comparisons):

| Function | q = 1 | q = 4 | q = 8 |
|---|---|---|---|
| Sphere | 6.7e-06 vs 3.7e-05, p = 0.055 | 1.8e-06 vs 5.2e-05, **p = 0.004** | 8.2e-07 vs 1.2e-04, **p = 2.5e-4** |
| Ackley | 0.073 vs 0.035, p = 0.98 | 0.012 vs 0.15, **p = 0.002** | 0.0033 vs 0.078, **p = 1.1e-4** |
| Rastrigin | 3.49 vs 4.48, p = 0.098 | 3.98 vs 5.97, p = 0.14 | 3.98 vs 5.97, p = 0.055 |

(medians, m = 12 vs m = 3). The advantage of more memeplexes holds at equal budget for q ≥ 4 on
Sphere and Ackley; at q = 1 and on Rastrigin it is not significant after
correction. The local-depth effect changes more: with m = 3, deeper local search
(q = 8) is now *worse* than q = 1 on Sphere (1.2e-04 vs 3.7e-05), so "larger q is
better" was largely a budget effect.

**SFLA vs PSO vs GA at 30,000 evaluations** (best SFLA setting per function, picked
by median on the same seeds, so slightly favoured; Holm-adjusted over six tests):

| Function | best SFLA (m, q) | SFLA median [IQR] | PSO median [IQR] | GA median [IQR] | SFLA vs PSO | SFLA vs GA |
|---|---|---|---|---|---|---|
| Sphere | 12, 8 | 8.2e-07 [4.5e-06] | 1.9e-27 [4.3e-27] | 8.4e-05 [6.5e-05] | PSO better, p < 1e-6 | SFLA better, p < 1e-5 |
| Ackley | 12, 8 | 3.3e-03 [7.9e-03] | 4.7e-13 [5.1e-13] | 1.4e-01 [1.5e-01] | PSO better, p < 1e-6 | SFLA better, p < 1e-6 |
| Rastrigin | 12, 1 | 3.49 [2.98] | 3.98 [4.23] | 0.73 [1.05] | no difference, p = 0.79 | GA better, p < 1e-5 |

PSO beats SFLA by many orders of magnitude on Sphere and Ackley. The simple GA is
the weakest of the three there but clearly the best on Rastrigin, where 8 of its
20 runs end within 0.1 of the optimum. SFLA beats the GA on Sphere and Ackley and
ties PSO on Rastrigin, but on no function does it beat the best baseline. Caveats:
no method was tuned, and only one budget and one dimension were tested.

## Outputs

- `results/fixed_shuffle_runs.csv`, `results/fixed_shuffle_summary.csv`: fixed-shuffle runs (with evaluations used)
- `results/equal_budget_runs.csv`, `results/equal_budget_summary.csv`, `results/equal_budget_tests.csv`
- `results/old_vs_new.csv`: the table above
- `results/prefix_check.csv`: per-run check that each equal-budget run extends its fixed-shuffle run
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
