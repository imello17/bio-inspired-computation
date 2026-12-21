"""Baselines for the equal-budget comparison: global-best PSO and a real-coded GA.

Both draw their initial population first, with the same call SFLA uses
(rng.uniform(lower, upper, (60, d))), so for a given seed all three methods
start from the same 60 points. Both run until the problem's budget is spent.
Neither was tuned for these benchmarks; parameters are textbook defaults.
"""

import numpy as np

from benchmarks import BudgetExhausted


def pso(problem, rng, swarm_size=60, inertia=0.729, c1=1.49445, c2=1.49445, vmax_fraction=0.5):
    """Synchronous global-best PSO (Clerc-Kennedy constriction-equivalent coefficients).

    Velocities start at zero and are clamped to +/- vmax_fraction * (upper - lower),
    i.e. Vmax = Xmax for these symmetric domains (Eberhart & Shi, 2000).
    Positions leaving the domain are clipped to the boundary.
    """
    lower, upper = problem.lower, problem.upper
    dimension = problem.dimension
    vmax = vmax_fraction * (upper - lower)

    position = rng.uniform(lower, upper, size=(swarm_size, dimension))
    velocity = np.zeros_like(position)
    try:
        fitness = problem.evaluate_many(position)
        personal_best = position.copy()
        personal_fitness = fitness.copy()
        global_best = personal_best[np.argmin(personal_fitness)].copy()
        while True:
            r1 = rng.random((swarm_size, dimension))
            r2 = rng.random((swarm_size, dimension))
            velocity = (inertia * velocity
                        + c1 * r1 * (personal_best - position)
                        + c2 * r2 * (global_best - position))
            velocity = np.clip(velocity, -vmax, vmax)
            position = np.clip(position + velocity, lower, upper)
            fitness = problem.evaluate_many(position)
            improved = fitness < personal_fitness
            personal_best[improved] = position[improved]
            personal_fitness[improved] = fitness[improved]
            global_best = personal_best[np.argmin(personal_fitness)].copy()
    except BudgetExhausted:
        pass


def sbx(parent_a, parent_b, rng, eta):
    """Simulated binary crossover (Deb & Agrawal, 1995), applied per gene."""
    u = rng.random(parent_a.shape)
    beta = np.where(u <= 0.5, (2.0 * u) ** (1.0 / (eta + 1.0)),
                    (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta + 1.0)))
    child_a = 0.5 * ((1.0 + beta) * parent_a + (1.0 - beta) * parent_b)
    child_b = 0.5 * ((1.0 - beta) * parent_a + (1.0 + beta) * parent_b)
    return child_a, child_b


def real_ga(problem, rng, population_size=60, tournament_size=2, crossover_prob=0.9,
            sbx_eta=15.0, mutation_prob=None, mutation_sigma_fraction=0.1, elites=1):
    """Generational real-coded GA.

    Binary tournament selection, SBX crossover (eta = 15, probability 0.9),
    Gaussian mutation per gene with probability 1/d and sigma = 0.1 * (upper - lower),
    clipping to the domain, and elitism of 1 (the best individual is copied unchanged).
    """
    lower, upper = problem.lower, problem.upper
    dimension = problem.dimension
    if mutation_prob is None:
        mutation_prob = 1.0 / dimension
    sigma = mutation_sigma_fraction * (upper - lower)

    population = rng.uniform(lower, upper, size=(population_size, dimension))
    try:
        fitness = problem.evaluate_many(population)

        def tournament():
            contenders = rng.integers(0, population_size, tournament_size)
            return population[contenders[np.argmin(fitness[contenders])]]

        while True:
            order = np.argsort(fitness)
            elite = population[order[:elites]].copy()
            elite_fitness = fitness[order[:elites]].copy()

            n_children = population_size - elites
            children = []
            while len(children) < n_children:
                parent_a, parent_b = tournament(), tournament()
                if rng.random() < crossover_prob:
                    child_a, child_b = sbx(parent_a, parent_b, rng, sbx_eta)
                else:
                    child_a, child_b = parent_a.copy(), parent_b.copy()
                children.extend([child_a, child_b])
            children = np.array(children[:n_children])
            mask = rng.random(children.shape) < mutation_prob
            children = children + mask * rng.normal(0.0, sigma, children.shape)
            children = np.clip(children, lower, upper)

            child_fitness = problem.evaluate_many(children)
            population = np.vstack([elite, children])
            fitness = np.concatenate([elite_fitness, child_fitness])
    except BudgetExhausted:
        pass
