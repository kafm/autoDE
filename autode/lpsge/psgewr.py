import secrets
import math

from autode.experiment.seeds import generate_random_inner_seed
import autode.sge.logger as logger
import autode.sge.grammar as grammar
import numpy as np
import time, copy
import fcntl
import os
import threading
from contextlib import contextmanager
from datetime import datetime
from dataclasses import dataclass
from autode.sge.parameters import params, DEFAULT_PARAMS, load_parameters
from joblib import Parallel, delayed, cpu_count
from typing import List, Callable
from autode.sge.operators.recombination import crossover
from autode.sge.operators.mutation import mutate, mutate_level, mutation_prob_mutation
from autode.sge.operators.selection import tournament
from autode.sge.operators.update import independent_update

_RUN_LOCK = threading.Lock()
_RUN_LOCK_PATH = f"/tmp/autode-psgewr-{os.getuid()}.lock"


@contextmanager
def _exclusive_training():
    """Reject overlapping training runs across threads and local user processes."""
    if not _RUN_LOCK.acquire(blocking=False):
        raise RuntimeError("Another PSGEWR training run is already active")
    try:
        # Keep the file in place: removing it could let another process lock a
        # different inode. The OS releases its lock if the owning process exits.
        with open(_RUN_LOCK_PATH, "a") as file:
            try:
                fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(
                    "Another PSGEWR training run is already active"
                ) from exc
            try:
                yield
            finally:
                fcntl.flock(file, fcntl.LOCK_UN)
    finally:
        _RUN_LOCK.release()


@dataclass
class EvalFn:
    fn: Callable[..., List[float]]
    optimal: List[float]


class PSGEWR:

    def __init__(
        self,
        evaluation_function: EvalFn,
        parameters_file: str,
        popsize: int,
        pmin: int = 2,
        elitesize: int = 2,
        rmethod: str = "kruns",
        nruns: int = 5,
        seed: int = None,
        shrink_population: bool = True,
        include_elites_in_shrink_cnt: bool = False,
        convergence_callback: Callable[[dict], None] | None = None,
        generations: int | None = None,
        max_design_evals: int | None = None,
    ):
        self._seed = secrets.randbits(32) if seed is None else seed
        self._shrink_population = shrink_population
        self._include_elites_in_shrink_cnt = include_elites_in_shrink_cnt
        self._convergence_callback = convergence_callback
        self._generations = generations
        if max_design_evals is not None and (
            type(max_design_evals) is not int or max_design_evals <= 0
        ):
            raise ValueError("max_design_evals must be a positive integer")
        self._max_design_evals = max_design_evals
        if nruns < 1:
            raise ValueError("nruns must be positive")
        # File-based searches start from defaults, not a previous search's
        # configuration. Without a file, retain explicit caller configuration.
        self._base_parameters = copy.deepcopy(
            DEFAULT_PARAMS if parameters_file is not None else params
        )
        self._parameters_file = parameters_file
        self._rmethod = rmethod
        self._nruns = nruns
        self._pinit = popsize
        self._popsize = popsize
        self._pmin = pmin
        self._elitesize = elitesize
        self._g = 0
        self._max_g = 0
        self._evaluation_function = evaluation_function.fn
        self._gfit = evaluation_function.optimal
        self._eval_seeds = None

    def _setup(self):
        self._g = 0
        self._max_g = 0
        self._numevals = 0
        self._popsize = self._pinit
        params.clear()
        params.update(copy.deepcopy(self._base_parameters))
        grammar.reset()
        if self._parameters_file is not None:
            load_parameters(file_name=self._parameters_file)
        if self._generations is not None:
            if self._generations < 0:
                raise ValueError("generations must be non-negative")
            params["GENERATIONS"] = self._generations
        params["SEED"] = self._seed
        params["POPSIZE"] = self._popsize
        if self._popsize <= 0:
            raise ValueError("popsize must be an integer greater than zero")
        if self._pmin > self._popsize:
            raise ValueError("pmin must be less than popsize")
        self._popsize = self._limit_batch_size(self._popsize)
        params["ELITISM"] = self._elitesize
        params["EXPERIMENT_NAME"] += "/" + str(params["LEARNING_FACTOR"] * 100)
        logger.prepare_dumps()
        self._generate_seeds()
        grammar.set_path(params["GRAMMAR"])
        grammar.read_grammar()
        grammar.set_max_tree_depth(params["MAX_TREE_DEPTH"])
        grammar.set_min_init_tree_depth(params["MIN_TREE_DEPTH"])

    def _generate_random_individual(self):
        genotype = [[] for _ in grammar.get_non_terminals()]
        tree_depth = grammar.recursive_individual_creation(
            genotype, grammar.start_rule()[0], 0
        )
        if params["ADAPTIVE_MUTATION"]:
            return {
                "genotype": genotype,
                "fitness": None,
                "tree_depth": tree_depth,
                "mutation_probs": [params["PROB_MUTATION"] for _ in genotype],
            }
        else:
            return {"genotype": genotype, "fitness": None, "tree_depth": tree_depth}

    def _make_initial_population(self):
        for i in range(self._popsize):
            yield self._generate_random_individual()

    def _get_candidate_individual(self, population):
        if np.random.uniform() < params["PROB_CROSSOVER"]:
            p1 = tournament(population, params["TSIZE"])
            p2 = tournament(population, params["TSIZE"])
            ni = crossover(p1, p2)
        else:
            ni = tournament(population, params["TSIZE"])
        if params["ADAPTIVE_MUTATION"]:
            # if we want to use Adaptive Facilitated Mutation
            ni = mutation_prob_mutation(ni)
            ni = mutate_level(ni)
        else:
            ni = mutate(ni, params["PROB_MUTATION"])
        return ni

    def run(self):
        with _exclusive_training():
            saved_parameters = copy.deepcopy(params)
            saved_random_state = np.random.get_state()
            try:
                return self._run()
            finally:
                # Do not leave adaptive parameters or RNG consumption behind
                # for the next training instance or the caller.
                params.clear()
                params.update(saved_parameters)
                np.random.set_state(saved_random_state)

    def _run(self):
        self._setup()
        population = list(self._make_initial_population())
        flag = False  # alternate False - best overall
        best = None
        self._max_g = self._infer_max_generations()
        self._g = 0
        self._evaluate_all(population)
        best_gen = copy.deepcopy(min(population, key=lambda x: x["fitness"]))
        best = copy.deepcopy(best_gen)
        self._report_convergence(0, population, len(population), best)
        if self._max_design_evals is not None:
            # Section IV-D: initialization is g=0; offspring start at g=1.
            self._g = 1
        print(f"Will run GE in parallel mode over {cpu_count()-1} cores")
        while self._continue_search():
            start_time = time.time()
            print(f"Started generation {self._g}")
            population.sort(key=lambda x: x["fitness"])
            popsize, elite_size = self._get_gen_pop_def()
            if not self._shrink_population or self._include_elites_in_shrink_cnt:
                popsize -= elite_size
            popsize = self._limit_batch_size(popsize)
            if not best:
                best = copy.deepcopy(population[0])
            elif population[0]["fitness"] <= best["fitness"]:
                best = copy.deepcopy(population[0])
            best_fit = best["fitness"]
            print(f"Best fit is {best_fit}")
            if not flag:
                independent_update(best, params["LEARNING_FACTOR"])
            else:
                independent_update(best_gen, params["LEARNING_FACTOR"])
            flag = not flag
            if params["ADAPTIVE_LF"]:
                params["LEARNING_FACTOR"] += params["ADAPTIVE_INCREMENT"]

            logger.evolution_progress(self._g, population, best, grammar.get_pcfg())

            print(
                f"Going to evolve {popsize} individuals and overall array size is {len(population)} where elite size is {elite_size}"
            )

            new_population = [
                self._get_candidate_individual(population) for _ in range(popsize)
            ]
            self._evaluate_all(new_population)
            new_population.sort(key=lambda x: x["fitness"])
            best_gen = copy.deepcopy(new_population[0])
            new_population += population[:elite_size]
            population = new_population
            self._report_convergence(
                self._g if self._max_design_evals is not None else self._g + 1,
                population, popsize,
                min((best, best_gen), key=lambda x: x["fitness"]),
            )
            print(f"Generation {self._g} took {(time.time() - start_time)} seconds")
            best_gen_fit = best_gen["fitness"]
            if self._max_design_evals is None and best_gen_fit == 0:
                print(
                    f"Will stop because best fit was found at generation {self._g} {best_gen_fit}"
                )
                break
            self._g += 1
        res = min([best, best_gen], key=lambda x: x["fitness"])
        res["num_g"] = self._g
        res["num_evals"] = self._numevals
        return res

    def _get_gen_pop_def(self):
        new_popsize = (
            max(self._pmin, round(self._pinit * (1 - self._g / self._max_g)))
            if self._shrink_population else self._pinit
        )
        elite_size = self._elite_count(new_popsize)
        return new_popsize, elite_size

    def _elite_count(self, population_size):
        return min(self._elitesize, population_size)

    def _infer_max_generations(self):
        """Infer a budget horizon including initialization.

        Proposed shrinkage schedules offspring directly. Conventional shrinkage
        and fixed populations reserve slots for retained elites.
        """
        if self._max_design_evals is None:
            return params["GENERATIONS"]
        remaining = self._max_design_evals - self._pinit
        if remaining <= 0:
            return 1
        if not self._shrink_population:
            if self._pinit <= self._elitesize:
                raise ValueError("population must exceed elites to evaluate new designs")
            return 1 + math.ceil(remaining / (self._pinit - self._elite_count(self._pinit)))
        if self._include_elites_in_shrink_cnt and self._pinit <= self._elitesize:
            raise ValueError("population must exceed elites to evaluate new designs")
        minimum_offspring = max(1, self._pmin)
        low, high = 2, 1 + math.ceil(remaining / minimum_offspring)

        def capacity_for(horizon):
            capacity = 0
            for g in range(1, horizon):
                size = max(self._pmin, round(self._pinit * (1 - g / horizon)))
                if self._include_elites_in_shrink_cnt:
                    size -= self._elite_count(size)
                capacity += size
            return capacity

        # With a zero minimum, rounding can leave late batches empty.
        while capacity_for(high) < remaining:
            high *= 2
        while low < high:
            horizon = (low + high) // 2
            if capacity_for(horizon) >= remaining:
                high = horizon
            else:
                low = horizon + 1
        return low

    def _continue_search(self):
        if self._max_design_evals is not None:
            return self._numevals // self._nruns < self._max_design_evals
        return self._g < self._max_g

    def _limit_batch_size(self, size):
        if self._max_design_evals is None:
            return size
        remaining = self._max_design_evals - self._numevals // self._nruns
        return min(size, remaining)

    def _report_convergence(self, generation, population, batch_size, best):
        """Report initialization (0) or a completed offspring generation.

        Population size includes retained elites; batch size counts newly
        evaluated designs. The callback receives a fresh dictionary of scalars.
        """
        if self._convergence_callback is not None:
            self._convergence_callback({
                "generation": generation,
                "population_size": len(population),
                "batch_size": batch_size,
                "design_evaluations": self._numevals // self._nruns,
                "best_rmse": float(best["fitness"]),
            })

    def _evaluate_all(self, individuals):
        phenotypes = []
        tree_depths = []
        mappings = []
        for i in individuals:
            mapping_values = [0 for _ in i["genotype"]]
            phen, tree_depth = grammar.mapping(i["genotype"], mapping_values)
            phenotypes.append(phen)
            tree_depths.append(tree_depth)
            mappings.append(mapping_values)
        curr_evals = self._numevals
        results = Parallel(n_jobs=-2)(
            delayed(self._evaluate)(phen, curr_evals + i * self._nruns)
            for i, phen in enumerate(phenotypes)
        )
        fitness_all = self._reduce_fitness(results)
        for i in range(len(results)):
            curr_evals += self._nruns
            if self._max_design_evals is not None:
                curr_evals = min(curr_evals, self._max_design_evals * self._nruns)
            ind = individuals[i]
            ind["phenotype"] = phenotypes[i]
            ind["fitness"] = fitness_all[i]
            ind["other_info"] = {"generation": self._g, "evals": curr_evals}
            ind["mapping_values"] = mappings[i]
            ind["tree_depth"] = tree_depths[i]
        self._numevals = curr_evals

    def _evaluate(self, individual, evaluation_offset):
        if self._max_design_evals is not None and max(
            self._numevals, evaluation_offset
        ) >= self._max_design_evals * self._nruns:
            return float("inf")
        start_time = time.time()
        res = [
            self._evaluation_function(
                individual,
                seed=self._eval_seeds[run],
            )
            for run in range(self._nruns)
        ]
        print("ind run took %s seconds" % (time.time() - start_time))
        return res

    def _reduce_fitness(self, results):
        fits = []
        for result in results:
            if np.isscalar(result):
                fits.append(float(result))
                continue
            error = 0
            N = len(result[0])
            R = self._nruns
            for f_result in result:
                error_f = 0
                for i in range(len(f_result)):
                    error_f += (f_result[i] - self._gfit[i]) ** 2
                error += error_f
            fit = np.sqrt((1 / (N * R)) * error)
            fits.append(fit)
        return fits

    def _generate_seeds(self):
        np.random.seed(self._seed)
        self._eval_seeds = generate_random_inner_seed(size=self._nruns)
