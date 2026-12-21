"""Original experiment: SFLA with a fixed number of shuffle cycles (200).

Sweeps m (memeplexes) in {3, 6, 12} and q (local steps per memeplex) in {1, 4, 8}
on 10-D Sphere, Ackley and Rastrigin, 20 seeds each. Every run stops after 200
shuffles, so settings with larger m*q spend more objective evaluations; the
evaluation count of every run is recorded to make that visible.

Outputs:
  results/fixed_shuffle_runs.csv     one row per run (final best, evaluations used)
  results/fixed_shuffle_summary.csv  median / IQR per setting
  figures/fixed_shuffle_convergence.png
  figures/fixed_shuffle_heatmap.png
  figures/population_snapshots.png
"""

import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np

import plot_style
from benchmarks import FUNCTIONS, Problem, objective
from sfla import memeplexes_of, sfla

HERE = Path(__file__).resolve().parent
FIG_DIR = HERE / "figures"
RESULTS_DIR = HERE / "results"

MEMEPLEX_OPTIONS = [3, 6, 12]
LOCAL_ITER_OPTIONS = [1, 4, 8]
CONFIGS = list(product(MEMEPLEX_OPTIONS, LOCAL_ITER_OPTIONS))
DIMENSION = 10
POPULATION_SIZE = 60
MAX_SHUFFLES = 200
TRIALS = 20


def seed_for(function_id, config_id, trial):
    return 20260427 + 10000 * function_id + 100 * config_id + trial


def run_setting(args):
    function_id, config_id = args
    function_name = FUNCTIONS[function_id]
    memeplex_count, local_iters = CONFIGS[config_id]
    rows, curves = [], []
    for trial in range(TRIALS):
        seed = seed_for(function_id, config_id, trial)
        problem = Problem(function_name, DIMENSION)
        _, fitness, history = sfla(
            problem,
            np.random.default_rng(seed),
            population_size=POPULATION_SIZE,
            memeplex_count=memeplex_count,
            local_iters=local_iters,
            max_shuffles=MAX_SHUFFLES,
        )
        rows.append(
            [function_name, DIMENSION, POPULATION_SIZE, memeplex_count, local_iters,
             trial, seed, float(np.min(fitness)), problem.evals]
        )
        curves.append(history)
    return function_name, (memeplex_count, local_iters), rows, np.array(curves)


def iqr(values):
    q25, q75 = np.percentile(values, [25, 75])
    return q75 - q25


def plot_convergence(histories):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharex=True)
    for axis, function_name in zip(axes, FUNCTIONS):
        for slot, memeplex_count in enumerate(MEMEPLEX_OPTIONS):
            curves = histories[function_name][(memeplex_count, 4)]
            x = np.arange(curves.shape[1])
            q25, median, q75 = np.percentile(curves, [25, 50, 75], axis=0)
            color = plot_style.SERIES[slot]
            axis.plot(x, median + 1e-14, color=color, label=f"m = {memeplex_count}")
            axis.fill_between(x, q25 + 1e-14, q75 + 1e-14, color=color, alpha=0.18, linewidth=0)
        axis.set_yscale("log")
        axis.set_title(function_name)
        axis.set_xlabel("Shuffle cycle")
    axes[0].set_ylabel("Best objective (log, lower is better)")
    axes[-1].legend(loc="upper right")
    fig.suptitle(
        "Fixed 200 shuffles, q = 4: median of 20 runs (band = interquartile range)",
        color=plot_style.TEXT, fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fixed_shuffle_convergence.png")
    plt.close(fig)


def plot_heatmap(summary, path, title, value_key, show_evals):
    """One panel per function; each panel has its own colour scale."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), constrained_layout=True)
    for axis, function_name in zip(axes, FUNCTIONS):
        matrix = np.zeros((len(MEMEPLEX_OPTIONS), len(LOCAL_ITER_OPTIONS)))
        evals = np.zeros_like(matrix)
        for i, m in enumerate(MEMEPLEX_OPTIONS):
            for j, q in enumerate(LOCAL_ITER_OPTIONS):
                entry = summary[(function_name, m, q)]
                matrix[i, j] = np.log10(max(entry[value_key], 1e-300))
                evals[i, j] = entry["median_evals"]
        image = axis.imshow(matrix, cmap=plot_style.SEQUENTIAL, aspect="auto")
        axis.grid(False)
        axis.set_title(function_name)
        axis.set_xticks(range(len(LOCAL_ITER_OPTIONS)), [str(q) for q in LOCAL_ITER_OPTIONS])
        axis.set_yticks(range(len(MEMEPLEX_OPTIONS)), [str(m) for m in MEMEPLEX_OPTIONS])
        axis.set_xlabel("Local steps per memeplex, q")
        axis.set_ylabel("Memeplexes, m")
        lo, hi = matrix.min(), matrix.max()
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                light_cell = (matrix[i, j] - lo) / (hi - lo + 1e-12) > 0.55
                ink = "#191919" if light_cell else plot_style.TEXT
                label = f"{matrix[i, j]:.1f}"
                if show_evals:
                    label += f"\n{evals[i, j] / 1000:.1f}k evals"
                axis.text(j, i, label, ha="center", va="center", fontsize=8, color=ink)
        colorbar = fig.colorbar(image, ax=axis, shrink=0.9)
        colorbar.set_label("log10 median final objective\n(lower is better)", color=plot_style.TEXT)
        colorbar.ax.tick_params(colors=plot_style.TEXT_MUTED)
        colorbar.outline.set_edgecolor(plot_style.GRID)
    fig.suptitle(title, color=plot_style.TEXT, fontsize=11)
    fig.savefig(path)
    plt.close(fig)


def plot_population_snapshots():
    """One 2-D Rastrigin run (m = 6, q = 4): frogs coloured by memeplex."""
    import matplotlib.pyplot as plt

    snapshot_shuffles = {0, 5, 25, 100}
    max_shuffles = 100
    memeplex_count = 6
    snapshots = {}

    def labels_for(memeplexes, n):
        labels = np.empty(n, dtype=int)
        for label, memeplex in enumerate(memeplexes):
            labels[memeplex] = label
        return labels

    def record(shuffle, frogs, memeplexes):
        if shuffle in snapshot_shuffles:
            snapshots[shuffle] = (frogs.copy(), labels_for(memeplexes, len(frogs)))

    problem = Problem("Rastrigin", 2)
    frogs, fitness, _ = sfla(
        problem, np.random.default_rng(314159), population_size=60,
        memeplex_count=memeplex_count, local_iters=4, max_shuffles=max_shuffles,
        on_shuffle=record,
    )
    final = memeplexes_of(np.argsort(fitness), memeplex_count)
    snapshots[max_shuffles] = (frogs.copy(), labels_for(final, len(frogs)))

    grid = np.linspace(problem.lower, problem.upper, 220)
    xx, yy = np.meshgrid(grid, grid)
    zz = objective("Rastrigin", np.column_stack([xx.ravel(), yy.ravel()])).reshape(xx.shape)

    # Six memeplexes need six identities; position (cluster) carries most of the
    # story, so colour here is a secondary cue.
    from matplotlib.colors import ListedColormap
    memeplex_colors = ListedColormap(plot_style.SERIES + ["#9887ef"])

    fig, axes = plt.subplots(1, 4, figsize=(10.5, 3.0), sharex=True, sharey=True)
    for axis, shuffle in zip(axes, sorted(snapshot_shuffles)):
        snapshot_frogs, labels = snapshots[shuffle]
        axis.contourf(xx, yy, zz, levels=28, cmap="Greys_r", alpha=0.55)
        axis.scatter(snapshot_frogs[:, 0], snapshot_frogs[:, 1], c=labels, cmap=memeplex_colors,
                     vmin=0, vmax=memeplex_count, s=18, edgecolor=plot_style.SURFACE, linewidth=0.5)
        axis.scatter([0.0], [0.0], marker="*", s=90, c="#efefef", edgecolor=plot_style.SURFACE, linewidth=0.5)
        axis.set_title(f"Shuffle {shuffle}")
        axis.set_xlim(problem.lower, problem.upper)
        axis.set_ylim(problem.lower, problem.upper)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xticks([-5, 0, 5])
        axis.set_yticks([-5, 0, 5])
        axis.grid(False)
        axis.set_xlabel("$x_1$")
    axes[0].set_ylabel("$x_2$")
    fig.suptitle("2-D Rastrigin, m = 6, q = 4: colour = memeplex, star = global optimum",
                 color=plot_style.TEXT, fontsize=11)
    fig.tight_layout(w_pad=0.4)
    fig.savefig(FIG_DIR / "population_snapshots.png")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    plot_style.apply()

    tasks = list(product(range(len(FUNCTIONS)), range(len(CONFIGS))))
    with ProcessPoolExecutor() as pool:
        outputs = list(pool.map(run_setting, tasks))

    rows = []
    histories = {name: {} for name in FUNCTIONS}
    summary = {}
    for function_name, config, setting_rows, curves in outputs:
        rows.extend(setting_rows)
        histories[function_name][config] = curves
        finals = [r[7] for r in setting_rows]
        evals = [r[8] for r in setting_rows]
        summary[(function_name, *config)] = {
            "median": float(np.median(finals)),
            "iqr": float(iqr(finals)),
            "median_evals": float(np.median(evals)),
            "min_evals": int(min(evals)),
            "max_evals": int(max(evals)),
        }
        print(f"{function_name:10s} m={config[0]:<2d} q={config[1]}  median={np.median(finals):.3e}  "
              f"evals median={np.median(evals):.0f} (min {min(evals)}, max {max(evals)})")

    with (RESULTS_DIR / "fixed_shuffle_runs.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["function", "dimension", "population", "memeplexes", "local_iters",
                         "trial", "seed", "final_best", "evaluations"])
        writer.writerows(rows)

    with (RESULTS_DIR / "fixed_shuffle_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["function", "memeplexes", "local_iters", "median_final", "iqr_final",
                         "median_evaluations", "min_evaluations", "max_evaluations"])
        for (function_name, m, q), s in summary.items():
            writer.writerow([function_name, m, q, f"{s['median']:.6e}", f"{s['iqr']:.6e}",
                             f"{s['median_evals']:.0f}", s["min_evals"], s["max_evals"]])

    plot_convergence(histories)
    plot_heatmap(
        summary, FIG_DIR / "fixed_shuffle_heatmap.png",
        "Fixed 200 shuffles: log10 median final objective (20 runs). "
        "Lighter = worse. Second line = median evaluations used.",
        "median", show_evals=True,
    )
    plot_population_snapshots()
    print(f"Wrote {RESULTS_DIR} and {FIG_DIR}")


if __name__ == "__main__":
    main()
