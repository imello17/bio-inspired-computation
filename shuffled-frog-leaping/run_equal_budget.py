"""Equal-budget experiment: SFLA grid vs PSO vs real-coded GA at 30,000 evaluations.

Every run, of every method and setting, stops after exactly BUDGET objective
evaluations (the initial population included).

Seeds: each SFLA setting uses exactly the seeds of the fixed-shuffle experiment
(run_fixed_shuffle.seed_for), so every equal-budget run is a continuation of the
corresponding fixed-shuffle run: its first E evaluations are identical, where E is
what that run used in the fixed experiment. The script checks this for every run
(results/prefix_check.csv). PSO and the GA use the seeds of the m = 3, q = 1
setting (20260427 + 10000 * function + trial), so for that setting all three
methods start from the same 60 points.

Why 30,000: in the fixed-200-shuffle experiment, runs used between 660 evaluations
(m = 3, q = 1) and 21,536 (m = 12, q = 8); see results/fixed_shuffle_summary.csv.
30,000 is above the most any original run used, so every setting gets at least as
many evaluations as it had before (the m = 3, q = 1 setting gets ~45x more), and it
equals 3,000 * d, a common budget scale for d = 10.

Outputs:
  results/equal_budget_runs.csv      one row per run
  results/equal_budget_summary.csv   median / IQR per function and method
  results/equal_budget_tests.csv     Wilcoxon rank-sum tests
  results/old_vs_new.csv             fixed-shuffle vs equal-budget medians per SFLA setting
  figures/equal_budget_heatmap.png
  figures/equal_budget_convergence.png
  figures/equal_budget_final_values.png
"""

import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
from scipy.stats import ranksums

import plot_style
from baselines import pso, real_ga
from benchmarks import FUNCTIONS, Problem
from run_fixed_shuffle import CONFIGS, plot_heatmap
from run_fixed_shuffle import seed_for as fixed_seed_for
from sfla import sfla

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
RESULTS_DIR = HERE / "results"

BUDGET = 30_000
DIMENSION = 10
POPULATION_SIZE = 60
TRIALS = 20
CHECKPOINT = 250  # convergence curves are stored every 250 evaluations

METHODS = [f"SFLA m={m} q={q}" for m, q in CONFIGS] + ["PSO", "GA"]


def seed_for(function_id, method, trial):
    if method.startswith("SFLA"):
        m, q = (int(part.split("=")[1]) for part in method.split()[1:])
        return fixed_seed_for(function_id, CONFIGS.index((m, q)), trial)
    return fixed_seed_for(function_id, 0, trial)  # PSO and GA: the m=3, q=1 seeds


def run_method(args):
    function_id, method = args
    function_name = FUNCTIONS[function_id]
    rows, curves, trajectories = [], [], []
    for trial in range(TRIALS):
        seed = seed_for(function_id, method, trial)
        rng = np.random.default_rng(seed)
        problem = Problem(function_name, DIMENSION, budget=BUDGET)
        shuffles = ""
        if method == "PSO":
            pso(problem, rng, swarm_size=POPULATION_SIZE)
        elif method == "GA":
            real_ga(problem, rng, population_size=POPULATION_SIZE)
        else:
            m, q = (int(part.split("=")[1]) for part in method.split()[1:])
            _, _, history = sfla(problem, rng, population_size=POPULATION_SIZE,
                                 memeplex_count=m, local_iters=q)
            shuffles = len(history) - 1
        assert problem.evals == BUDGET, (method, problem.evals)
        rows.append([function_name, method, trial, seed, problem.best, problem.evals, shuffles])
        curves.append(problem.best_so_far[CHECKPOINT - 1 :: CHECKPOINT].copy())
        trajectories.append(problem.best_so_far.copy())
    return function_name, method, rows, np.array(curves), trajectories


def check_prefix(trajectories):
    """Each equal-budget SFLA run must reproduce its fixed-shuffle run as a prefix."""
    fixed_path = RESULTS_DIR / "fixed_shuffle_runs.csv"
    if not fixed_path.exists():
        print("results/fixed_shuffle_runs.csv not found; run run_fixed_shuffle.py first to check prefixes")
        return
    with fixed_path.open() as f:
        fixed = {(r["function"], int(r["memeplexes"]), int(r["local_iters"]), int(r["trial"])): r
                 for r in csv.DictReader(f)}
    rows, matches = [], 0
    for fn in FUNCTIONS:
        for m, q in CONFIGS:
            for trial, trajectory in enumerate(trajectories[(fn, f"SFLA m={m} q={q}")]):
                r = fixed[(fn, m, q, trial)]
                evals, old_final = int(r["evaluations"]), float(r["final_best"])
                same = bool(trajectory[evals - 1] == old_final)
                matches += same
                rows.append([fn, m, q, trial, r["seed"], evals, old_final, trajectory[evals - 1],
                             trajectory[-1], same])
    with (RESULTS_DIR / "prefix_check.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["function", "memeplexes", "local_iters", "trial", "seed", "fixed_evaluations",
                         "fixed_final_best", "equal_budget_best_at_fixed_evaluations",
                         "equal_budget_final_best", "identical"])
        writer.writerows(rows)
    print(f"Prefix check: {matches}/{len(rows)} equal-budget SFLA runs reproduce their fixed-shuffle run exactly")
    assert matches == len(rows), "an equal-budget run diverged from its fixed-shuffle run"


def iqr(values):
    q25, q75 = np.percentile(values, [25, 75])
    return q75 - q25


def holm(p_values):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p_values)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p) - rank) * p[index])
        adjusted[index] = min(1.0, running)
    return adjusted


def plot_convergence(curves, best_sfla):
    import matplotlib.pyplot as plt

    x = np.arange(1, BUDGET // CHECKPOINT + 1) * CHECKPOINT
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), sharex=True)
    for axis, function_name in zip(axes, FUNCTIONS):
        series = [(best_sfla[function_name], "SFLA (best setting)"), ("PSO", "PSO"), ("GA", "GA")]
        for slot, (method, label) in enumerate(series):
            data = np.maximum(curves[(function_name, method)], 1e-300)
            q25, median, q75 = np.percentile(data, [25, 50, 75], axis=0)
            color = plot_style.SERIES[slot]
            axis.plot(x, median, color=color, label=label)
            axis.fill_between(x, q25, q75, color=color, alpha=0.18, linewidth=0)
        axis.set_yscale("log")
        axis.set_title(f"{function_name} (SFLA {best_sfla[function_name][5:]})")
        axis.set_xlabel("Objective evaluations")
        axis.xaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k")
    axes[0].set_ylabel("Best objective (log, lower is better)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"Equal budget ({BUDGET:,} evaluations, 10-D): median of 20 runs, band = IQR",
                 color=plot_style.TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG_DIR / "equal_budget_convergence.png")
    plt.close(fig)


def plot_final_values(finals, best_sfla):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    rng = np.random.default_rng(0)  # jitter only
    for axis, function_name in zip(axes, FUNCTIONS):
        methods = [best_sfla[function_name], "PSO", "GA"]
        labels = ["SFLA\n" + best_sfla[function_name][5:], "PSO", "GA"]
        for slot, method in enumerate(methods):
            values = np.maximum(finals[(function_name, method)], 1e-300)
            jitter = rng.uniform(-0.12, 0.12, len(values))
            axis.scatter(np.full(len(values), slot) + jitter, values, s=22,
                         color=plot_style.SERIES[slot], edgecolor=plot_style.SURFACE, linewidth=0.6, zorder=3)
            axis.hlines(np.median(values), slot - 0.28, slot + 0.28, color=plot_style.TEXT, linewidth=2, zorder=4)
        axis.set_yscale("log")
        axis.set_xticks(range(3), labels)
        axis.set_xlim(-0.6, 2.6)
        axis.set_title(function_name)
        axis.grid(axis="x", visible=False)
    axes[0].set_ylabel("Final best objective (log, lower is better)")
    fig.suptitle(f"Final values after {BUDGET:,} evaluations: one dot per seed, bar = median",
                 color=plot_style.TEXT, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "equal_budget_final_values.png")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    plot_style.apply()

    tasks = list(product(range(len(FUNCTIONS)), METHODS))
    with ProcessPoolExecutor() as pool:
        outputs = list(pool.map(run_method, tasks))

    rows, finals, curves = [], {}, {}
    trajectories = {}
    for function_name, method, method_rows, method_curves, method_trajectories in outputs:
        rows.extend(method_rows)
        finals[(function_name, method)] = np.array([r[4] for r in method_rows])
        curves[(function_name, method)] = method_curves
        trajectories[(function_name, method)] = method_trajectories

    check_prefix(trajectories)

    with (RESULTS_DIR / "equal_budget_runs.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["function", "method", "trial", "seed", "final_best", "evaluations",
                         "shuffles_completed"])
        writer.writerows(rows)

    # Summary: median and IQR per function and method.
    with (RESULTS_DIR / "equal_budget_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["function", "method", "median_final", "iqr_final", "q25", "q75"])
        for function_name in FUNCTIONS:
            for method in METHODS:
                v = finals[(function_name, method)]
                q25, q75 = np.percentile(v, [25, 75])
                writer.writerow([function_name, method, f"{np.median(v):.6e}", f"{q75 - q25:.6e}",
                                 f"{q25:.6e}", f"{q75:.6e}"])
                print(f"{function_name:10s} {method:16s} median={np.median(v):.3e}  IQR={q75 - q25:.3e}")

    # Best SFLA setting per function (lowest median), chosen on these same seeds.
    sfla_methods = METHODS[:-2]
    best_sfla = {fn: min(sfla_methods, key=lambda mth: np.median(finals[(fn, mth)])) for fn in FUNCTIONS}

    # Wilcoxon rank-sum tests.
    tests = []
    for fn in FUNCTIONS:
        for baseline in ["PSO", "GA"]:
            tests.append(("best SFLA vs baseline", fn, best_sfla[fn], baseline))
    for fn in FUNCTIONS:
        for q in [1, 4, 8]:
            tests.append(("m=12 vs m=3 at equal budget", fn, f"SFLA m=12 q={q}", f"SFLA m=3 q={q}"))
    p_values = [ranksums(finals[(fn, a)], finals[(fn, b)]).pvalue for _, fn, a, b in tests]
    families = {}
    for i, test in enumerate(tests):
        families.setdefault(test[0], []).append(i)
    adjusted = np.empty(len(tests))
    for indices in families.values():
        adjusted[indices] = holm([p_values[i] for i in indices])

    with (RESULTS_DIR / "equal_budget_tests.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["family", "function", "method_a", "method_b", "median_a", "median_b",
                         "ranksum_statistic", "p_value", "p_holm_within_family", "lower_median"])
        print("\nWilcoxon rank-sum tests (two-sided; Holm-adjusted within each family):")
        for (family, fn, a, b), p, p_adj in zip(tests, p_values, adjusted):
            statistic = ranksums(finals[(fn, a)], finals[(fn, b)]).statistic
            ma, mb = np.median(finals[(fn, a)]), np.median(finals[(fn, b)])
            writer.writerow([family, fn, a, b, f"{ma:.6e}", f"{mb:.6e}", f"{statistic:.4f}",
                             f"{p:.3e}", f"{p_adj:.3e}", a if ma < mb else b])
            print(f"  {fn:10s} {a:16s} ({ma:.3e}) vs {b:16s} ({mb:.3e})  p={p:.2e}  p_holm={p_adj:.2e}")

    # Old (fixed 200 shuffles) vs new (equal budget) per SFLA setting.
    fixed_path = RESULTS_DIR / "fixed_shuffle_summary.csv"
    if fixed_path.exists():
        with fixed_path.open() as f:
            fixed = {(r["function"], int(r["memeplexes"]), int(r["local_iters"])): r for r in csv.DictReader(f)}
        with (RESULTS_DIR / "old_vs_new.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["function", "memeplexes", "local_iters", "fixed_median_final",
                             "fixed_median_evaluations", "equal_budget_median_final",
                             "equal_budget_iqr_final", "equal_budget_evaluations"])
            for fn in FUNCTIONS:
                for m, q in CONFIGS:
                    old = fixed[(fn, m, q)]
                    v = finals[(fn, f"SFLA m={m} q={q}")]
                    writer.writerow([fn, m, q, old["median_final"], old["median_evaluations"],
                                     f"{np.median(v):.6e}", f"{iqr(v):.6e}", BUDGET])

    summary = {}
    for fn in FUNCTIONS:
        for m, q in CONFIGS:
            v = finals[(fn, f"SFLA m={m} q={q}")]
            summary[(fn, m, q)] = {"median": float(np.median(v)), "median_evals": BUDGET}
    plot_heatmap(summary, FIG_DIR / "equal_budget_heatmap.png",
                 f"Equal budget ({BUDGET:,} evaluations): log10 median final objective (20 runs). Lighter = worse.",
                 "median", show_evals=False)
    plot_convergence(curves, best_sfla)
    plot_final_values(finals, best_sfla)
    print(f"\nBest SFLA setting per function: {best_sfla}")


if __name__ == "__main__":
    main()
