"""Niching with Restricted Tournament Selection (RTS) on a five-peak function.

Question: on P1(x) = sin^6(5*pi*x), x in [0, 1] (five equal peaks at 0.1, 0.3, ...,
0.9; Singh & Deb, 2006), does replacing global survivor selection with RTS keep
the population on all five peaks, and how does that depend on the window size w?

Both variants share selection (binary tournament), crossover and mutation; they
differ only in replacement:
  * Elitist (mu+lambda) truncation (baseline): parents and offspring are pooled
    and the best 50 survive, regardless of where they are.
  * RTS (Harik, 1995): each offspring samples w individuals, finds the closest one
    (|x_offspring - x_member|), and replaces it if the offspring is at least as fit.

Outputs:
  results/main_comparison.csv  peaks found per run, both variants
  results/window_sweep.csv     peaks found per run and w
  results/window_sweep_summary.csv  per-w mean, std, min, max and counts
  figures/example_runs.png, figures/peaks_found.png, figures/window_sweep.png

Usage: python rts_experiment.py [--runs N]   (default 30; --runs 15 reproduces the
first 15 runs of the original write-up exactly, since seeds are 0..N-1)
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

import plot_style

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
RESULTS_DIR = HERE / "results"

POP_SIZE = 50
GENS = 200
W_MAIN = 20  # window size for the main comparison (as in Singh & Deb, 2006, Table 2)
W_VALUES = [2, 5, 10, 20, 30, 40]
PEAK_LOCATIONS = np.array([0.1, 0.3, 0.5, 0.7, 0.9])

BASELINE = "Elitist (μ+λ) truncation"
RTS = "RTS"


def P1(x):
    """Singh & Deb (2006) P1: five equal peaks on [0, 1]."""
    return np.sin(5 * np.pi * x) ** 6


# --- variation ---------------------------------------------------------------

def initialize(pop_size, rng):
    return rng.uniform(0, 1, pop_size)


def crossover(parents, cx_prob, rng):
    """Arithmetic crossover with a random weight: children lie between the parents."""
    pop = parents.copy()
    idx = np.arange(len(pop))
    rng.shuffle(idx)
    for i in range(0, len(idx) - 1, 2):
        if rng.random() < cx_prob:
            a, b = pop[idx[i]], pop[idx[i + 1]]
            alpha = rng.random()
            pop[idx[i]] = alpha * a + (1 - alpha) * b
            pop[idx[i + 1]] = (1 - alpha) * a + alpha * b
    return np.clip(pop, 0, 1)


def mutate(pop, mut_prob, mut_strength, rng):
    """Gaussian mutation, applied to each individual with probability mut_prob."""
    mask = rng.random(len(pop)) < mut_prob
    pop[mask] += rng.normal(0, mut_strength, mask.sum())
    return np.clip(pop, 0, 1)


# --- selection and replacement -----------------------------------------------

def tournament_select(pop, fitness, k, rng):
    """k-tournament selection; returns a parent pool the size of the population."""
    selected = np.empty(len(pop))
    for i in range(len(pop)):
        contenders = rng.integers(0, len(pop), k)
        selected[i] = pop[contenders[np.argmax(fitness[contenders])]]
    return selected


def truncation_replace(pop, fitness, offspring, off_fitness):
    """Elitist (mu+lambda) truncation: pool parents and offspring, keep the best mu."""
    combined = np.concatenate([pop, offspring])
    combined_fit = np.concatenate([fitness, off_fitness])
    order = np.argsort(combined_fit)[::-1]
    return combined[order[: len(pop)]], combined_fit[order[: len(pop)]]


def rts_replace(pop, fitness, offspring, off_fitness, w, rng):
    """Restricted tournament replacement (Harik, 1995)."""
    new_pop = pop.copy()
    new_fit = fitness.copy()
    for i in range(len(offspring)):
        idx = rng.choice(len(pop), min(w, len(pop)), replace=False)
        closest = idx[np.argmin(np.abs(new_pop[idx] - offspring[i]))]
        if off_fitness[i] >= new_fit[closest]:
            new_pop[closest] = offspring[i]
            new_fit[closest] = off_fitness[i]
    return new_pop, new_fit


def run_ga(use_rts, rng, pop_size=POP_SIZE, generations=GENS,
           cx_prob=0.7, mut_prob=0.8, mut_strength=0.02, w=W_MAIN):
    pop = initialize(pop_size, rng)
    fitness = P1(pop)
    for _ in range(generations):
        parents = tournament_select(pop, fitness, k=2, rng=rng)
        offspring = mutate(crossover(parents, cx_prob, rng), mut_prob, mut_strength, rng)
        off_fitness = P1(offspring)
        if use_rts:
            pop, fitness = rts_replace(pop, fitness, offspring, off_fitness, w, rng)
        else:
            pop, fitness = truncation_replace(pop, fitness, offspring, off_fitness)
    return pop, fitness


def peaks_found(pop, tol=0.05, min_fitness=0.95):
    """A peak counts as found if some individual within +/-tol of it has fitness >= min_fitness."""
    found = 0
    for peak in PEAK_LOCATIONS:
        nearby = pop[np.abs(pop - peak) < tol]
        if len(nearby) > 0 and np.max(P1(nearby)) >= min_fitness:
            found += 1
    return found


# --- figures -----------------------------------------------------------------

def plot_example_runs(baseline_runs, rts_runs, show_runs):
    import matplotlib.pyplot as plt

    x_curve = np.linspace(0, 1, 500)
    fig, axes = plt.subplots(2, len(show_runs), figsize=(11, 5.4), sharey=True)
    for col, run in enumerate(show_runs):
        for row, (runs, name, color) in enumerate(
            [(baseline_runs, BASELINE, plot_style.SERIES[1]), (rts_runs, f"RTS, w={W_MAIN}", plot_style.SERIES[0])]
        ):
            ax = axes[row, col]
            pop = runs[run]
            ax.plot(x_curve, P1(x_curve), color=plot_style.TEXT_MUTED, linewidth=1.2)
            ax.scatter(pop, P1(pop), color=color, s=22, edgecolor=plot_style.SURFACE, linewidth=0.5, zorder=3)
            ax.set_title(f"{name}, run {run + 1}: {peaks_found(pop)}/5 peaks", fontsize=9)
            ax.set_xlim(0, 1)
            ax.set_ylim(-0.05, 1.12)
            ax.grid(False)
            if row == 1:
                ax.set_xlabel("x")
            if col == 0:
                ax.set_ylabel("P1(x)")
    fig.suptitle(f"Final populations (50 individuals, 200 generations) on P1(x) = sin⁶(5πx)",
                 color=plot_style.TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "example_runs.png")
    plt.close(fig)


def plot_peaks_found(peaks_baseline, peaks_rts, n_runs):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    counts = np.arange(6)
    width = 0.38
    for offset, (values, name, color) in zip(
        [-width / 2 - 0.01, width / 2 + 0.01],
        [(peaks_baseline, BASELINE, plot_style.SERIES[1]), (peaks_rts, f"RTS, w={W_MAIN}", plot_style.SERIES[0])],
    ):
        heights = [values.count(k) for k in counts]
        ax.bar(counts + offset, heights, width, color=color, label=name)
    ax.set_xticks(counts)
    ax.set_xlabel("Peaks found (of 5)")
    ax.set_ylabel("Runs")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center")
    ax.set_title(f"Peaks found in each of {n_runs} runs")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "peaks_found.png")
    plt.close(fig)


def plot_window_sweep(sweep, peaks_baseline, n_runs):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    rng = np.random.default_rng(0)  # jitter only
    for w in W_VALUES:
        values = np.array(sweep[w])
        ax.scatter(w + rng.uniform(-0.8, 0.8, len(values)), values + rng.uniform(-0.12, 0.12, len(values)),
                   s=12, color=plot_style.SERIES[0], alpha=0.55, linewidth=0)
    means = [np.mean(sweep[w]) for w in W_VALUES]
    ax.plot(W_VALUES, means, color=plot_style.TEXT, marker="o", markersize=6, label="RTS, mean")
    ax.axhline(np.mean(peaks_baseline), color=plot_style.SERIES[1], linestyle="--", linewidth=1.5,
               label=f"{BASELINE}, mean")
    ax.set_xticks(W_VALUES)
    ax.set_yticks(range(6))
    ax.set_ylim(-0.3, 5.4)
    ax.set_xlabel("Window size w")
    ax.set_ylabel("Peaks found (of 5)")
    ax.set_title(f"Peaks found vs RTS window size ({n_runs} runs per w; dots = runs)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "window_sweep.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=30)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    n_runs = args.runs

    FIG_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    plot_style.apply()

    # Main comparison.
    baseline_runs, rts_runs = [], []
    for seed in range(n_runs):
        baseline_runs.append(run_ga(False, np.random.default_rng(seed * 100))[0])
        rts_runs.append(run_ga(True, np.random.default_rng(seed * 100 + 1), w=W_MAIN)[0])
    peaks_baseline = [peaks_found(p) for p in baseline_runs]
    peaks_rts = [peaks_found(p) for p in rts_runs]

    print(f"{BASELINE} - peaks found per run: {peaks_baseline}")
    print(f"RTS (w={W_MAIN})              - peaks found per run: {peaks_rts}")
    print(f"{BASELINE} - mean {np.mean(peaks_baseline):.2f} +/- {np.std(peaks_baseline):.2f}")
    print(f"RTS (w={W_MAIN})              - mean {np.mean(peaks_rts):.2f} +/- {np.std(peaks_rts):.2f}")

    with (RESULTS_DIR / "main_comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "baseline_seed", "rts_seed", "peaks_elitist_truncation", f"peaks_rts_w{W_MAIN}"])
        for seed in range(n_runs):
            writer.writerow([seed + 1, seed * 100, seed * 100 + 1, peaks_baseline[seed], peaks_rts[seed]])

    # Window-size sweep.
    sweep = {}
    for w in W_VALUES:
        sweep[w] = [peaks_found(run_ga(True, np.random.default_rng(seed * 77 + w), w=w)[0])
                    for seed in range(n_runs)]

    with (RESULTS_DIR / "window_sweep.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["w", "run", "seed", "peaks_found"])
        for w in W_VALUES:
            for seed, value in enumerate(sweep[w]):
                writer.writerow([w, seed + 1, seed * 77 + w, value])

    header = ["w", "mean", "std", "min", "max"] + [f"runs_{k}_peaks" for k in range(6)]
    with (RESULTS_DIR / "window_sweep_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        print(f"\nWindow-size sweep ({n_runs} runs per w):")
        print(f"{'w':>3} {'mean':>5} {'std':>5} {'min':>3} {'max':>3}   runs with 0/1/2/3/4/5 peaks")
        for w in W_VALUES:
            v = sweep[w]
            dist = [v.count(k) for k in range(6)]
            writer.writerow([w, f"{np.mean(v):.3f}", f"{np.std(v):.3f}", min(v), max(v)] + dist)
            print(f"{w:>3} {np.mean(v):5.2f} {np.std(v):5.2f} {min(v):3d} {max(v):3d}   "
                  + "/".join(str(c) for c in dist))

    plot_example_runs(baseline_runs, rts_runs, show_runs=[0, 5, 10])
    plot_peaks_found(peaks_baseline, peaks_rts, n_runs)
    plot_window_sweep(sweep, peaks_baseline, n_runs)
    print(f"\nWrote {RESULTS_DIR} and {FIG_DIR}")


if __name__ == "__main__":
    main()
