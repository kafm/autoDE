"""IPOP-CMA-ES with the restart schedule of Auger and Hansen (CEC 2005)."""

import numpy as np
from cmaes import CMA

from autode.core import StopCondition
from autode.core.context import SearchContext
from autode.experiment import Benchmark


def ipop_cmaes(problem: Benchmark, ndims=None, stop_condition=None, seed=None):
    """Minimize a benchmark and return the best point and its fitness.

    Explicit arguments override ProblemInstance settings. With no stopping
    condition, use the paper's 10,000 evaluations per dimension and 1e-8
    objective-error target when the optimum is known.
    """
    if ndims is None:
        ndims = getattr(problem, "ndims", None)
    if ndims is None or ndims < 2:
        raise ValueError("CMA requires at least two dimensions")
    if seed is None:
        seed = getattr(problem, "seed", None)
    if stop_condition is None:
        stop_condition = getattr(problem, "stop_condition", None)
    if stop_condition is None:
        optimum = getattr(problem, "global_optimum", getattr(problem, "bias", None))
        stop_condition = StopCondition(
            max_evals=10_000 * ndims,
            callback=lambda ctx: optimum is not None and ctx.best()[1] - optimum < 1e-8,
        )

    lower = np.broadcast_to(problem.lb, (ndims,))
    upper = np.broadcast_to(problem.ub, (ndims,))
    if not np.all(np.isfinite(lower) & np.isfinite(upper) & (lower < upper)):
        raise ValueError("bounds must be finite with lower < upper")
    if hasattr(problem, "problem"):
        evaluate = problem.problem  # ProblemInstance objectives take a batch.
    else:
        def evaluate(points):
            return [problem(point) for point in points]

    rng = np.random.default_rng(seed)
    unit_bounds = np.tile([0.0, 1.0], (ndims, 1))
    population_size = None
    budget = stop_condition.max_evals()
    context = SearchContext(
        evaluate, stop_condition,
        lambda: budget if budget is not None else np.iinfo(np.int64).max,
        stop_condition.max_gen, lower, upper, ndims, rng,
    )
    while context.hasNext():
        optimizer = CMA(
            mean=rng.random(ndims), sigma=0.5, bounds=unit_bounds,
            population_size=population_size, seed=int(rng.integers(2**32)),
        )
        while True:
            size = min(optimizer.population_size, context.max_evals() - context.num_evals())
            candidates = np.array([optimizer.ask() for _ in range(size)])
            values = context.evaluate_many(lower + (upper - lower) * candidates)
            context.next()
            if not context.hasNext():
                return context.best()
            optimizer.tell(list(zip(candidates, values)))
            if optimizer.should_stop():
                population_size = 2 * optimizer.population_size
                break
    return context.best()


if __name__ == "__main__":
    def ackley(x):
        return (-20 * np.exp(-0.2 * np.sqrt(np.mean(x**2)))
                - np.exp(np.mean(np.cos(2 * np.pi * x))) + np.e + 20)

    problem = Benchmark(fn=ackley, bias=0, lb=-32.768, ub=32.768)
    point, value = ipop_cmaes(problem, ndims=2, seed=0)
    print(f"Best fitness: {value:.12g} at {point}")
