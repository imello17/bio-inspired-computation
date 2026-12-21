"""Benchmark objectives and an evaluation counter with an optional budget."""

import numpy as np

# name -> (lower bound, upper bound); every function has its minimum f(0) = 0.
BOUNDS = {
    "Sphere": (-5.12, 5.12),
    "Ackley": (-32.768, 32.768),
    "Rastrigin": (-5.12, 5.12),
}
FUNCTIONS = list(BOUNDS)


def objective(name, x):
    """Evaluate benchmark `name` on one point (shape (d,)) or a batch (shape (n, d))."""
    dimension = x.shape[-1]
    if name == "Sphere":
        return np.sum(x * x, axis=-1)
    if name == "Ackley":
        square_mean = np.mean(x * x, axis=-1)
        cosine_mean = np.mean(np.cos(2.0 * np.pi * x), axis=-1)
        return -20.0 * np.exp(-0.2 * np.sqrt(square_mean)) - np.exp(cosine_mean) + 20.0 + np.e
    if name == "Rastrigin":
        return 10.0 * dimension + np.sum(x * x - 10.0 * np.cos(2.0 * np.pi * x), axis=-1)
    raise ValueError(f"unknown benchmark: {name}")


class BudgetExhausted(Exception):
    """Raised when an optimizer asks for an evaluation past the budget."""


class Problem:
    """Counts objective evaluations, tracks the best value seen, and enforces a budget.

    With `budget=None` the counter only counts. With a budget, the evaluation that
    would exceed it raises BudgetExhausted, so every run spends exactly `budget`
    evaluations (a batch that straddles the limit is evaluated up to the limit).
    """

    def __init__(self, name, dimension, budget=None):
        self.name = name
        self.dimension = dimension
        self.lower, self.upper = BOUNDS[name]
        self.budget = budget
        self.evals = 0
        self.best = np.inf
        # best_so_far[k] = best value after k+1 evaluations (only kept with a budget)
        self.best_so_far = np.empty(budget) if budget is not None else None

    def _record(self, values):
        values = np.atleast_1d(values)
        running = np.minimum.accumulate(np.concatenate(([self.best], values)))[1:]
        if self.best_so_far is not None:
            self.best_so_far[self.evals : self.evals + len(values)] = running
        self.best = float(running[-1])
        self.evals += len(values)

    def __call__(self, x):
        """Evaluate a single point; returns a Python float."""
        if self.budget is not None and self.evals >= self.budget:
            raise BudgetExhausted
        value = float(objective(self.name, x))
        self._record(value)
        return value

    def evaluate_many(self, xs):
        """Evaluate a batch of points; returns an array of values."""
        n = len(xs)
        if self.budget is not None:
            allowed = self.budget - self.evals
            if allowed <= 0:
                raise BudgetExhausted
            if allowed < n:
                self._record(objective(self.name, xs[:allowed]))
                raise BudgetExhausted
        values = objective(self.name, xs)
        self._record(values)
        return values
