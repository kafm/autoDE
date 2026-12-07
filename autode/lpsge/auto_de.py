from __future__ import annotations
from autode.core import (
    create_optimizer,
    BatchUpdateMethod as UpdateMethod,
    Params,
    ParamGenerator,
    ensemble,
    PubSub,
)
from typing import List
from autode.experiment.seeds import generate_random_inner_seed
import autode.operators as ops
from functools import partial
import numpy as np
import time
import uuid
from dataclasses import dataclass, replace
from typing import Callable, List, Optional
from autode.core.stop_condition import StopCondition
from autode.lpsge.psgewr import PSGEWR, EvalFn
from autode.lpsge.random_search import RandomSearch

def _build_update_strategy(picker, mutation, crossover, reparation, convergence_booster):
    return UpdateMethod(
        picker=picker,
        mutation=mutation,
        crossover=crossover,
        reparation=reparation,
        selection=ops.selection.elitist(),
        convergence_booster=convergence_booster
    )


def _build_param_generator(init_val, get_strategy, repair_strategy, learning_strategy):
    return lambda id: ParamGenerator(
        id=id,
        initial_value=init_val,
        get_strategy=get_strategy,
        repair_strategy=repair_strategy,
        learning_strategy=learning_strategy,
    )

class _Optimizer: 
    def __init__(self, events, stop_condition, seed=None):
        self._events = events
        self._stop_condition = stop_condition
        self._params = None
        self._seed = seed

    def __call__(self, resize_strategy, update_strategy, archive, popsize, params, seed=None):
        if seed is not None:
            self._seed = seed
        optimizer = create_optimizer(
            init_strategy=self._get_init_strategy(popsize),
            resize_strategy=resize_strategy,
            update_strategy=[update_strategy],
            archive=archive,
            events=self._events,
            params=params,
            stop_condition=self._stop_condition,
            seed=self._seed
        )
        def callback(fit_fn, lb, ub, ndims):
            res = optimizer(fit_fn, lb, ub, ndims)
            del self._events
            del self._params
            return res
        return callback
    
    def _get_init_strategy(self, popsize):
        return ops.population.init.random_batch(popsize)


class _Mutation:
    def __init__(self, events):
        self.rand_1 = partial(ops.mutation.rand_y, diff_size=1)
        self.rand_2 = partial(ops.mutation.rand_y, diff_size=2)
        self.best_1 = partial(ops.mutation.best_y, diff_size=1)
        self.best_2 = partial(ops.mutation.best_y, diff_size=2)
        self.rand_to_best_1 = partial(ops.mutation.rand_to_best_y, diff_size=1)
        self.rand_to_best_2 = partial(ops.mutation.rand_to_best_y, diff_size=2)
        self.current_to_rand_1 = partial(ops.mutation.current_to_rand_y, diff_size=1)
        self.current_to_best_1 = partial(ops.mutation.current_to_best_y, diff_size=1)
        self.rand_to_pbest_1 = ops.mutation.rand_to_pbest
        self.current_to_pbest_1 = ops.mutation.current_to_pbest
        self.current_to_pbestw_1 = ops.mutation.current_to_pbestw
        self.current_to_ord_best_1 = ops.mutation.current_to_ord_best
        self.current_to_ord_pbest_1 = ops.mutation.current_to_ord_pbest
        self.cma = partial(ops.mutation.cma, events=events)


class _Croosover:
    def __init__(self, events):
        self.binomial = ops.crossover.binomial
        self.binomial_with_cauchy_perturbation = (
            ops.crossover.binomial_with_cauchy_perturbation
        )
        self.exponential = ops.crossover.exponential
        self.multiple_exponential = ops.crossover.multiple_exponential
        self.shuffled_exponential = ops.crossover.shuffled_exponential
        self.all = ops.crossover.all


class _Reparation:
    def __init__(self, events):
        self.middle_from_parent = ops.reparation.middle_from_parent
        self.clip = ops.reparation.clip


class _Linear:
    def __init__(self, events):
        self.eval = partial(ops.params.eval.linear, events=events)

class _Random:
    def __init__(self, events):
        self.uniform = ops.params.random.uniform
        self.boolean = ops.params.random.boolean
        self.range = partial(ops.params.random.range, events=events)


def get_locals(stop_condition, ndims, _events = None, seed=None):
    events = _events if _events is not None else PubSub()
    return {
        "np": np,
        "Ignore": None,
        "ndims": ndims,
        "ensemble": ensemble,
        "Params": lambda m: Params(memory=m,events=events),
        "popsize": None,
        "lpsr": ops.population.lpsr,
        "archive": ops.archive.fixed,
        "picker": ops.picker.default,
        "mutation": _Mutation(events=events),
        "crossover": _Croosover(events=events),
        "reparation": _Reparation(events=events),
        "linear": _Linear(events=events),
        "random": _Random(events=events),
        "update_strategy": _build_update_strategy,
        "param_strategy": _build_param_generator,
        "create_optimizer": _Optimizer(events=events, stop_condition=stop_condition, seed=seed),
        "jade": ops.params.jade,
        "shade": ops.params.shade,
        "ilshade": ops.params.ilshade,
        "jso": ops.params.jso,
        "lshade": ops.params.lshade,
        "dbshade": ops.params.dbshade,
        "nshade": ops.params.nshade,
        "lshadespa": ops.params.lshadespa,
        "booster": ops.booster,
    }

def auto_de_eval(individual: str, problem: ProblemInstance, invalid_fitness: float=float("inf"))->float:
    fit = None
    locals = get_locals(stop_condition=problem.stop_condition, ndims=problem.ndims, seed=problem.seed)
    try:
        parts = individual.split("\\n")
        for part in parts:
            cpart = compile(part, f'algo{uuid.uuid4()}', "exec", dont_inherit=True)
            exec(cpart, locals ) #
        fit = locals["optimizer"](problem.problem, problem.lb, problem.ub, problem.ndims)[1]
    except Exception as e:
        print(f"Failed: {repr(e)}")
        print(individual)
        fit = invalid_fitness
    return fit

def auto_de_evals(
    individual: str, problems: List[ProblemInstance], seed: int
)->List[float]:
    if seed is None:
        raise ValueError(f"No seeds for {len(problems)} problems.")
    results = []
    seeds = generate_random_inner_seed(rng=np.random.default_rng(seed), size=len(problems))
    for index, problem in enumerate(problems):
        run_seed = seeds[index]
        results.append(auto_de_eval(individual, replace(problem, seed=run_seed)))
    return results

@dataclass
class ProblemInstance:
   problem: Callable[[List[float]], float]
   ndims: int
   lb: float
   ub: float
   global_optimum: float
   stop_condition: StopCondition
   name: Optional[str] = None
   seed: Optional[int] = None

def search_optimizer(
    problems: List[ProblemInstance],   
    parameters_file, 
    popsize: int, 
    pmin: int = 2,
    elitesize: int = 2,
    rmethod:str ="kruns", 
    nruns: int = 5,
    seed: Optional[int] = None,
    shrink_population: bool = True,
    convergence_callback: Optional[Callable[[dict], None]] = None,
    search_strategy: str = "psge",
    generations: Optional[int] = None,
    max_design_evals: Optional[int] = None,
    include_elites_in_shrink_cnt: bool = False,
):
    """Search DE designs using the existing parameter-file configuration.

    With shrinkage, include_elites_in_shrink_cnt=True reserves slots for
    elites (conventional). False retains elites in addition to offspring.

    max_design_evals counts candidate designs, including initialization, not
    their repeated DE runs or objective calls. When supplied it replaces the
    generation/optimal-fitness stop, truncating the final batch to fit exactly.
    """
    start_time = time.time()
    print(f"Starting search at {start_time}")
    if search_strategy not in ("psge", "random"):
        raise ValueError(f"Unknown search strategy: {search_strategy}")
    search_type = PSGEWR if search_strategy == "psge" else RandomSearch
    res = search_type(
        evaluation_function=EvalFn(
            fn=partial(auto_de_evals, problems=problems),
            optimal=[problem.global_optimum for problem in problems]
        ),
        parameters_file=parameters_file,
        popsize=popsize, 
        pmin=pmin,
        elitesize=elitesize,
        rmethod=rmethod, 
        nruns=nruns,
        seed=seed,
        shrink_population=shrink_population,
        include_elites_in_shrink_cnt=include_elites_in_shrink_cnt,
        convergence_callback=convergence_callback,
        generations=generations,
        max_design_evals=max_design_evals,
    ).run()
    res["runtime"] = time.time() - start_time
    return res


def run_auto_de(individual: str, problem: ProblemInstance, invalid_fitness: float=float("inf"))->float:
    locals = get_locals(stop_condition=problem.stop_condition, ndims=problem.ndims, seed=problem.seed)
    parts = individual.split("\\n")
    for part in parts:
        cpart = compile(part, f'algo{uuid.uuid4()}', "exec", dont_inherit=True)
        exec(cpart, locals ) #
    return locals["optimizer"](problem.problem, problem.lb, problem.ub, problem.ndims)
