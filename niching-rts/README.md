# Niching with restricted tournament selection

**Question.** A genetic algorithm with global survivor selection collapses onto a
single optimum even when several are equally good. Does restricted tournament
selection (RTS) keep the population on every peak, and how large does its window
`w` need to be?

**Test function.** `P1(x) = sin^6(5πx)` on `[0, 1]` (Singh & Deb, 2006): five
peaks of height 1 at x = 0.1, 0.3, 0.5, 0.7, 0.9. A peak counts as *found* if some
final individual lies within ±0.05 of it with fitness ≥ 0.95.

**Methods.** Both variants use 50 real-valued individuals, 200 generations,
binary tournament selection, arithmetic crossover with a random weight
(probability 0.7) and Gaussian mutation (σ = 0.02, probability 0.8 per
individual). They differ only in replacement:

- **Elitist (μ+λ) truncation** (baseline): parents and offspring are pooled and
  the best 50 survive, wherever they are.
- **RTS** (Harik, 1995): each offspring samples `w` population members, finds
  the closest one in x, and replaces it if the offspring is at least as fit.

30 seeds for the main comparison (w = 20) and 30 seeds per window size in the
sweep over w ∈ {2, 5, 10, 20, 30, 40}.

## Run

```sh
pip install -r requirements.txt
python rts_experiment.py            # 30 runs (about 2 minutes)
python rts_experiment.py --runs 15  # the original 15-run setting
```

Seeds are `100*i` (baseline), `100*i + 1` (RTS) and `77*i + w` (sweep) for run
`i = 0..N-1`, so the first 15 runs are the same as in the 15-run setting.

## Outputs

- `results/main_comparison.csv`: peaks found per run, both variants
- `results/window_sweep.csv`, `results/window_sweep_summary.csv`: per-run and per-w results
- `figures/example_runs.png`: final populations of three runs of each variant
- `figures/peaks_found.png`: distribution of peaks found
- `figures/window_sweep.png`: peaks found vs `w`

## Results (30 runs)

**Main comparison (w = 20).** Elitist (μ+λ) truncation ended on exactly 1 of 5
peaks in all 30 runs; RTS ended on all 5 peaks in all 30 runs.

**Window-size sweep** (30 runs per w; counts are runs ending with 0/1/2/3/4/5 peaks):

| w | mean peaks | std | min | max | runs with 0/1/2/3/4/5 peaks |
|---:|---:|---:|---:|---:|---|
| 2 | 2.10 | 0.65 | 1 | 3 | 0/5/17/8/0/0 |
| 5 | 3.00 | 0.82 | 2 | 5 | 0/0/8/16/4/2 |
| 10 | 4.73 | 0.44 | 4 | 5 | 0/0/0/0/8/22 |
| 20 | 5.00 | 0.00 | 5 | 5 | 0/0/0/0/0/30 |
| 30 | 5.00 | 0.00 | 5 | 5 | 0/0/0/0/0/30 |
| 40 | 5.00 | 0.00 | 5 | 5 | 0/0/0/0/0/30 |

Even w = 2 beats the baseline (every run keeps at least one extra peak, most keep
two or three), but reliable coverage of all five peaks needs w ≥ 20 here; at w = 10
about a quarter of runs lose one peak. With 50 individuals and five niches, a window
of 20 almost always contains a member of the offspring's own niche.

## Note on theory

Osuna & Sudholt (2022) prove a window-size condition, `w ≥ 2.5 μ ln n`, for RTS
on the bitstring problem TwoMax, where `n` is the bitstring length. That
condition does not carry over numerically to this real-valued,
five-peak problem (with μ = 50 it would demand a window larger than the whole
population), so it is used here only qualitatively: too small a window lets an
offspring replace a member of a different niche, and the sweep shows where that
stops happening for this problem.

## References

- Harik, G. R. (1995). Finding multimodal solutions using restricted tournament selection. *ICGA*.
- Singh, G., & Deb, K. (2006). Comparison of multi-modal optimization algorithms based on evolutionary algorithms. *GECCO*.
- Osuna, E. C., & Sudholt, D. (2022). Runtime analysis of restricted tournament selection for bimodal optimisation. arXiv:2201.06485.
