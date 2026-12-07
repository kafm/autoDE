"""Independent grammar sampling with the same candidate evaluation as PSGEWR."""
import copy
import math

from autode.lpsge.psgewr import PSGEWR
from autode.sge.parameters import params


class RandomSearch(PSGEWR):
    """Sample fixed-size batches without learning, selection, or variation."""

    def _infer_max_generations(self):
        if self._max_design_evals is None:
            return super()._infer_max_generations()
        # Random search has no retained elites: every sample is evaluated.
        return 1 + max(0, math.ceil((self._max_design_evals - self._pinit) / self._pinit))

    def _run(self):
        self._setup()
        self._max_g = self._infer_max_generations()
        best = None
        # Initialization is generation 0, followed by GENERATIONS new batches.
        generation = 0
        while True:
            self._g = max(0, generation - 1)
            self._popsize = self._limit_batch_size(self._pinit)
            population = list(self._make_initial_population())
            self._evaluate_all(population)
            batch_best = min(population, key=lambda x: x["fitness"])
            if best is None or batch_best["fitness"] <= best["fitness"]:
                best = copy.deepcopy(batch_best)
            self._report_convergence(generation, population, len(population), best)
            if self._max_design_evals is not None:
                if not self._continue_search():
                    break
            elif generation >= self._max_g or (generation > 0 and batch_best["fitness"] == 0):
                break
            generation += 1
        best["num_g"] = (
            generation if self._max_design_evals is not None or generation >= self._max_g
            else self._g
        )
        best["num_evals"] = self._numevals
        return best
