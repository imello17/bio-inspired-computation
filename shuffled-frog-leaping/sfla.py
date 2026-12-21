"""Continuous shuffled frog-leaping algorithm (SFLA).

One shuffle cycle:
  1. sort all frogs by objective value (lower is better);
  2. deal them into m memeplexes round-robin, so every memeplex gets a mix of ranks;
  3. in each memeplex, q times: move the worst frog toward the memeplex best; if that
     does not improve it, move it toward the global best; if that also fails, replace
     it with a uniformly random frog;
  4. merge the memeplexes and repeat.

Each local step costs 1 to 3 objective evaluations, so the cost of a shuffle depends
on m, q, and how often leaps fail.
"""

import numpy as np

from benchmarks import BudgetExhausted


def memeplexes_of(sorted_indices, memeplex_count):
    """Round-robin split of frog indices (sorted best-first) into memeplexes."""
    return [sorted_indices[start::memeplex_count] for start in range(memeplex_count)]


def sfla(
    problem,
    rng,
    population_size=60,
    memeplex_count=6,
    local_iters=4,
    smax_fraction=0.25,
    max_shuffles=None,
    on_shuffle=None,
):
    """Run SFLA until `max_shuffles` cycles are done or the problem's budget runs out.

    `on_shuffle(shuffle, frogs, memeplexes)` is called at the start of each cycle
    (used for the population snapshots); it must not draw random numbers.

    Returns (frogs, fitness, best_history), where best_history[k] is the best
    objective in the population after k completed shuffles.
    """
    lower, upper = problem.lower, problem.upper
    dimension = problem.dimension
    smax = smax_fraction * (upper - lower)

    frogs = rng.uniform(lower, upper, size=(population_size, dimension))
    fitness = problem.evaluate_many(frogs)
    best_history = [float(np.min(fitness))]

    shuffle = 0
    try:
        while max_shuffles is None or shuffle < max_shuffles:
            sorted_indices = np.argsort(fitness)
            global_best = frogs[sorted_indices[0]].copy()
            memeplexes = memeplexes_of(sorted_indices, memeplex_count)
            if on_shuffle is not None:
                on_shuffle(shuffle, frogs, memeplexes)

            for memeplex in memeplexes:
                for _ in range(local_iters):
                    local_sorted = memeplex[np.argsort(fitness[memeplex])]
                    best_index = local_sorted[0]
                    worst_index = local_sorted[-1]
                    worst_frog = frogs[worst_index].copy()
                    worst_fitness = fitness[worst_index]

                    # 1) leap toward the memeplex best
                    step = rng.random(dimension) * (frogs[best_index] - worst_frog)
                    step = np.clip(step, -smax, smax)
                    candidate = np.clip(worst_frog + step, lower, upper)
                    candidate_fitness = problem(candidate)

                    # 2) leap toward the global best
                    if candidate_fitness >= worst_fitness:
                        step = rng.random(dimension) * (global_best - worst_frog)
                        step = np.clip(step, -smax, smax)
                        candidate = np.clip(worst_frog + step, lower, upper)
                        candidate_fitness = problem(candidate)

                    # 3) random restart
                    if candidate_fitness >= worst_fitness:
                        candidate = rng.uniform(lower, upper, size=dimension)
                        candidate_fitness = problem(candidate)

                    frogs[worst_index] = candidate
                    fitness[worst_index] = candidate_fitness

            best_history.append(float(np.min(fitness)))
            shuffle += 1
    except BudgetExhausted:
        pass

    return frogs, fitness, best_history
