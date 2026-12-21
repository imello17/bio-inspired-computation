# Bio-inspired computation studies

Small, self-contained experiments with nature-inspired optimizers: evolution
strategies, differential evolution, niching genetic algorithms and the shuffled
frog-leaping algorithm. Each study asks one question, runs every method
on fixed seeds and with an explicit evaluation budget, reports medians with
interquartile ranges (plus a rank-sum test where two methods are compared), and
regenerates all of its tables and figures from a single script. The figures are
rendered for a dark background.

| Study | Question | Methods |
|---|---|---|
| [es-vs-differential-evolution](es-vs-differential-evolution/) | On 20-D Rosenbrock's curved valley, does a self-adaptive ES keep up with differential evolution at the same number of evaluations? | (μ, λ)-ES from scratch, SciPy differential evolution |
| [niching-rts](niching-rts/) | Does restricted tournament selection keep a GA on all five peaks of a multimodal function, and how large must its window be? | Real-coded GA with elitist (μ+λ) truncation vs restricted tournament selection |
| [shuffled-frog-leaping](shuffled-frog-leaping/) | How do memeplex count and local-search depth shape SFLA, and does the picture survive an equal evaluation budget against PSO and a GA? | SFLA, global-best PSO, real-coded GA. Co-authored with Saurabh Dingwani. |

## Running

Python 3.12. From the repository root:

```sh
python -m venv .venv
.venv/Scripts/activate            # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r shuffled-frog-leaping/requirements.txt
cd shuffled-frog-leaping && python run_fixed_shuffle.py && python run_equal_budget.py
```

Each folder has its own `requirements.txt` (pinned versions) and README with the
exact commands and run times. Outputs go to the folder's `figures/` and `results/`.
