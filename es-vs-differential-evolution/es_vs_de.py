"""Self-adaptive (mu, lambda)-ES vs differential evolution on 20-D Rosenbrock.

Question: Rosenbrock's curved, non-separable valley needs coordinated steps across
neighbouring coordinates. Does an ES whose mutation adapts one step size per
coordinate (but has no recombination) keep up with differential evolution (DE),
whose difference vectors are built from the population itself?

  * ES (written from scratch): (mu=20, lambda=140), self-adaptive per-coordinate
    sigma with tau = 1/sqrt(2n) and tau' = 1/sqrt(2 sqrt n), comma selection.
    500 generations = 140 * 500 = 70,000 objective evaluations.
  * DE: scipy.optimize.differential_evolution (strategy best1bin, popsize 20 per
    dimension = 400 vectors, tol=0, polish=False). DE keeps a trial vector only if
    it is at least as good as its target (greedy one-to-one replacement).

Two budgets are run, with 30 seeds each (seed = 13 * trial, so trials 0-4 are the
original five):
  * equal budget: DE stopped at 70,000 evaluations (400 initial + 174 iterations),
    the same number the ES uses;
  * original budget: DE for 500 iterations (200,400 evaluations), as in the first
    write-up, kept for comparison.

Outputs:
  results/runs.csv, results/summary.csv, results/tests.csv, results/convergence.csv
  figures/convergence.png, figures/final_values.png, figures/rosenbrock_landscape.png
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution
from scipy.stats import ranksums

import plot_style

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
RESULTS_DIR = HERE / "results"

N_DIMS = 20
LOWER, UPPER = -2.0, 2.0
BOUNDS = [(LOWER, UPPER)] * N_DIMS
TRIALS = 30
ES_MU, ES_LAMBDA, ES_GENERATIONS = 20, 140, 500
BUDGET = ES_LAMBDA * ES_GENERATIONS  # 70,000
DE_POPSIZE = 20  # per dimension -> 400 vectors
DE_ITERS_EQUAL = BUDGET // (DE_POPSIZE * N_DIMS) - 1  # 174 -> 400 * 175 = 70,000
DE_ITERS_ORIGINAL = 500


def rosenbrock(x):
    x = np.asarray(x)
    return np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)


class Counted:
    """Wraps the objective and logs (evaluations so far, best so far)."""

    def __init__(self):
        self.evals = 0
        self.best = np.inf

    def __call__(self, x):
        value = rosenbrock(x)
        self.evals += 1
        self.best = min(self.best, value)
        return value


def run_es(seed, mu=ES_MU, lam=ES_LAMBDA, generations=ES_GENERATIONS):
    """(mu, lambda)-ES with self-adaptive per-coordinate step sizes.

    Returns (final best of the last generation, [(evaluations, best this generation)]).
    """
    rng = np.random.default_rng(seed)
    f = Counted()
    tau = 1.0 / np.sqrt(2.0 * N_DIMS)
    tau_prime = 1.0 / np.sqrt(2.0 * np.sqrt(N_DIMS))

    pop_x = rng.uniform(LOWER, UPPER, (mu, N_DIMS))
    pop_sigma = rng.uniform(0.1, 0.5, (mu, N_DIMS))
    trace = []
    for _ in range(generations):
        offspring_x = np.empty((lam, N_DIMS))
        offspring_sigma = np.empty((lam, N_DIMS))
        for k in range(lam):
            parent = rng.integers(mu)
            sigma = pop_sigma[parent] * np.exp(tau * rng.standard_normal()
                                               + tau_prime * rng.standard_normal(N_DIMS))
            sigma = np.clip(sigma, 1e-6, 1.5)
            offspring_x[k] = np.clip(pop_x[parent] + sigma * rng.standard_normal(N_DIMS), LOWER, UPPER)
            offspring_sigma[k] = sigma
        fitness = np.array([f(x) for x in offspring_x])
        top = np.argsort(fitness)[:mu]  # comma selection: parents are discarded
        pop_x, pop_sigma = offspring_x[top], offspring_sigma[top]
        trace.append((f.evals, fitness[top[0]]))
    return trace[-1][1], trace, f.evals


def run_de(seed, maxiter):
    f = Counted()
    trace = []

    def callback(intermediate_result):
        trace.append((f.evals, intermediate_result.fun))

    result = differential_evolution(f, bounds=BOUNDS, maxiter=maxiter, popsize=DE_POPSIZE,
                                    seed=seed, callback=callback, tol=0, polish=False)
    return result.fun, trace, f.evals


def median_iqr(values):
    q25, q50, q75 = np.percentile(values, [25, 50, 75])
    return q50, q75 - q25, q25, q75


def plot_convergence(traces):
    import matplotlib.pyplot as plt

    grid = np.arange(1, BUDGET // 1_000 + 1) * 1_000  # every 1,000 evaluations
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    table = {"evaluations": grid}
    for slot, (method, label) in enumerate([("ES", "ES (μ=20, λ=140)"), ("DE equal budget", "DE (scipy)")]):
        curves = []
        for trace in traces[method]:
            evals, best = np.array(trace).T
            # best-so-far as a step function of evaluations
            idx = np.searchsorted(evals, grid, side="right") - 1
            curves.append(np.minimum.accumulate(best)[np.clip(idx, 0, None)])
        q25, median, q75 = np.percentile(np.array(curves), [25, 50, 75], axis=0)
        key = "es" if method == "ES" else "de"
        table[f"{key}_median"], table[f"{key}_q25"], table[f"{key}_q75"] = median, q25, q75
        color = plot_style.SERIES[slot]
        ax.plot(grid, median, color=color, label=label)
        ax.fill_between(grid, q25, q75, color=color, alpha=0.18, linewidth=0)
    ax.set_yscale("log")
    ax.set_xlabel("Objective evaluations")
    ax.set_ylabel("Best objective (log, lower is better)")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k")
    ax.set_title(f"20-D Rosenbrock, equal budget of {BUDGET:,} evaluations: median of {TRIALS} runs, band = IQR")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "convergence.png")
    plt.close(fig)

    # Median / IQR of best-so-far across seeds, every 1,000 evaluations.
    columns = list(table)
    with (RESULTS_DIR / "convergence.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for i in range(len(grid)):
            writer.writerow([int(grid[i])] + [f"{table[c][i]:.6g}" for c in columns[1:]])


def plot_final_values(finals):
    import matplotlib.pyplot as plt

    methods = [("ES", "ES\n70k evals"), ("DE equal budget", "DE\n70k evals"),
               ("DE original budget", "DE\n200k evals")]
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    rng = np.random.default_rng(0)  # jitter only
    for slot, (method, label) in enumerate(methods):
        values = finals[method]
        color = plot_style.SERIES[min(slot, 1)]
        ax.scatter(slot + rng.uniform(-0.12, 0.12, len(values)), values, s=22, color=color,
                   alpha=1.0 if slot < 2 else 0.45, edgecolor=plot_style.SURFACE, linewidth=0.6, zorder=3)
        ax.hlines(np.median(values), slot - 0.28, slot + 0.28, color=plot_style.TEXT, linewidth=2, zorder=4)
    ax.set_yscale("log")
    ax.set_xticks(range(3), [m[1] for m in methods])
    ax.set_xlim(-0.6, 2.6)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Final best objective (log)")
    ax.set_title(f"Final values, {TRIALS} seeds (dot = run, bar = median)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "final_values.png")
    plt.close(fig)


def plot_landscape():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    x = np.linspace(-2, 2, 400)
    X, Y = np.meshgrid(x, x)
    Z = 100.0 * (Y - X ** 2) ** 2 + (1.0 - X) ** 2
    contour = ax.contourf(X, Y, np.log1p(Z), levels=40, cmap=plot_style.SEQUENTIAL)
    colorbar = fig.colorbar(contour, ax=ax)
    colorbar.set_label("log(1 + f(x₁, x₂))  (lighter = higher)", color=plot_style.TEXT)
    colorbar.ax.tick_params(colors=plot_style.TEXT_MUTED)
    ax.plot(1, 1, marker="*", markersize=14, color="#efefef", markeredgecolor=plot_style.SURFACE,
            linestyle="none")
    ax.annotate("minimum (1, 1)", xy=(1, 1), xytext=(1.0, 0.62), ha="right", color="#efefef", fontsize=9)
    ax.grid(False)
    ax.set_xlabel("x₁")
    ax.set_ylabel("x₂")
    ax.set_title("2-D Rosenbrock: a narrow curved valley")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "rosenbrock_landscape.png")
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    FIG_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    plot_style.apply()

    finals = {"ES": [], "DE equal budget": [], "DE original budget": []}
    traces = {"ES": [], "DE equal budget": []}
    rows = []
    print(f"Running {TRIALS} seeds on {N_DIMS}-D Rosenbrock...")
    for trial in range(TRIALS):
        seed = 13 * trial
        es_final, es_trace, es_evals = run_es(seed)
        de_final, de_trace, de_evals = run_de(seed, DE_ITERS_EQUAL)
        de0_final, _, de0_evals = run_de(seed, DE_ITERS_ORIGINAL)
        assert es_evals == BUDGET and de_evals == BUDGET, (es_evals, de_evals)
        for method, value, evals in [("ES", es_final, es_evals), ("DE equal budget", de_final, de_evals),
                                     ("DE original budget", de0_final, de0_evals)]:
            finals[method].append(value)
            rows.append([method, trial, seed, evals, value])
        traces["ES"].append(es_trace)
        traces["DE equal budget"].append(de_trace)
        print(f"  seed {seed:3d}: ES {es_final:9.4f} | DE @70k {de_final:9.4f} | DE @{de0_evals} {de0_final:9.4f}")

    with (RESULTS_DIR / "runs.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "trial", "seed", "evaluations", "final_best"])
        writer.writerows(rows)

    print("\nmethod               evals     median      IQR        q25        q75")
    with (RESULTS_DIR / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "evaluations", "median", "iqr", "q25", "q75", "mean", "std"])
        for method, values in finals.items():
            evals = BUDGET if method != "DE original budget" else DE_POPSIZE * N_DIMS * (DE_ITERS_ORIGINAL + 1)
            med, spread, q25, q75 = median_iqr(values)
            writer.writerow([method, evals, f"{med:.6g}", f"{spread:.6g}", f"{q25:.6g}", f"{q75:.6g}",
                             f"{np.mean(values):.6g}", f"{np.std(values):.6g}"])
            print(f"{method:20s} {evals:7d} {med:10.4f} {spread:10.4f} {q25:10.4f} {q75:10.4f}")

    with (RESULTS_DIR / "tests.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method_a", "method_b", "ranksum_statistic", "p_value"])
        for other in ["DE equal budget", "DE original budget"]:
            test = ranksums(finals["ES"], finals[other])
            writer.writerow(["ES", other, f"{test.statistic:.4f}", f"{test.pvalue:.3e}"])
            print(f"Wilcoxon rank-sum ES vs {other}: statistic {test.statistic:.3f}, p = {test.pvalue:.2e}")

    plot_convergence(traces)
    plot_final_values(finals)
    plot_landscape()
    print(f"\nWrote {RESULTS_DIR} and {FIG_DIR}")


if __name__ == "__main__":
    main()
