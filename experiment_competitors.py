import math
import sys
from pathlib import Path
from functools import partial

import numpy as np
from autode.experiment import Experiment, Benchmark
import autode.operators as ops
from autode.core import (
    create_optimizer,
    BatchUpdateMethod as UpdateMethod,
    Params,
    ensemble,
    PubSub
)
import autode.operators as ops
from experiment_autode import CEC_PROBLEMS, cec_instance
from autode.experiment.seeds import read_seed_schedule
from ipop_cmaes import ipop_cmaes

def lshade_spacma(problem: Benchmark, ndims=None, stop_condition=None, popsize=None, f=.5, cr=.5, h=5, p=.11, r_arc=1.4, p_ensemble=.5, learning_rate=.8, seed=None):
    events = PubSub()
    params = Params(events=events, memory=ops.params.lshade.memory(h))
    fit_fn = problem.problem
    lb=problem.lb
    ub=problem.ub
    search = create_optimizer(
        seed=seed,
        events=events,
        init_strategy=ops.population.init.random_batch(popsize),
        resize_strategy=ops.population.lpsr(pmin=4),
        update_strategy=[
            UpdateMethod(
                mutation=ensemble.either(
                    ops.mutation.current_to_pbest(
                        f=params.adaptative(ops.params.lshadespa.cauchy(initial_value=f)),
                        p=p, 
                        include_archive=True
                    ),
                    ops.mutation.cma(events=events), 
                    params.adaptative(ops.params.random.boolean(low=.2,high=.8, p=p_ensemble, weighted=True, learning_rate=learning_rate))
                ),
                crossover=ops.crossover.binomial(
                    params.adaptative(ops.params.lshade.normal(initial_value=cr))
                ),
                reparation=ops.reparation.middle_from_parent(),
                selection=ops.selection.elitist(),
            )
        ],
        stop_condition=stop_condition,
        archive=ops.archive.fixed(round(popsize*r_arc)),
        params=params,
    )
    return search(fit_fn, lb, ub, ndims)

def nlshade(problem:Benchmark, ndims=None, popsize=None, stop_condition=None, f=.5, cr=.5, r_arc=2.6, seed=None):
    events = PubSub()
    params = Params(events=events, memory=ops.params.nshade.memory())
    fit_fn = problem.problem
    lb=problem.lb
    ub=problem.ub
    search = create_optimizer(
        seed=seed,
        events=events,
        init_strategy=ops.population.init.random_batch(popsize),
        resize_strategy=ops.population.lpsr(pmin=4),
        update_strategy=[
            UpdateMethod(
                mutation=ops.mutation.current_to_pbest(
                    f=params.adaptative(ops.params.nshade.cauchy(initial_value=f)),
                    p=params.adaptative(ops.params.random.uniform(low=2/popsize, high=0.2)),
                    include_archive=True
                ),
                crossover=ops.crossover.binomial(
                    params.adaptative(ops.params.nshade.normal(initial_value=cr))
                ),
                reparation=ops.reparation.middle_from_parent(),
                selection=ops.selection.elitist(),
            )
        ],
        stop_condition=stop_condition,
        archive=ops.archive.fixed(round(popsize*r_arc)),
        params=params,
    )
    return search(fit_fn, lb, ub, ndims)

def ebde(problem:Benchmark, ndims=None, popsize=None, stop_condition=None, h=None, f=.5, cr=.5, p=.11, seed=None): #, include_archive=False
    events = PubSub()
    fit_fn = problem.problem
    lb=problem.lb
    ub=problem.ub
    params = Params(events=events, memory=ops.params.shade.memory(popsize if h is None else h))
    search = create_optimizer(
        seed=seed,
        events=events,
        init_strategy=ops.population.init.random_batch(popsize),
        update_strategy=[
            UpdateMethod(
                mutation=ops.mutation.current_to_ord_pbest(
                    params.adaptative(ops.params.jade.cauchy(initial_value=f)),
                    #p=p,
                    p=params.adaptative(ops.params.random.uniform(low=p, high=0.2)),
                    include_archive=False
                ),
                crossover=ops.crossover.binomial(
                    params.adaptative(ops.params.jade.normal(initial_value=cr))
                ),
                reparation=ops.reparation.clip(),
                selection=ops.selection.elitist(),
            )
        ],
        stop_condition=stop_condition,
        #archive=ops.archive.fixed(round(popsize)),
        params=params,
    )
    return search(fit_fn, lb, ub, ndims)  

def eblshade(problem:Benchmark, ndims=None, popsize=None, stop_condition=None, h=5, f=.5, cr=.5, p=.11, r_arc=2.6, seed=None):
    events = PubSub()
    fit_fn = problem.problem
    lb=problem.lb
    ub=problem.ub
    params = Params(events=events, memory=ops.params.lshade.memory(h))
    search = create_optimizer(
        seed=seed,
        events=events,
        init_strategy=ops.population.init.random_batch(popsize),
        resize_strategy=ops.population.lpsr(pmin=4),
        update_strategy=[
            UpdateMethod(
                mutation=ensemble.either(
                    ops.mutation.current_to_pbest(
                        f=params.adaptative(ops.params.lshade.cauchy(initial_value=f)),
                        p=p,
                        include_archive=True
                    ),
                    ops.mutation.current_to_ord_pbest(
                    params.adaptative(ops.params.jade.cauchy(initial_value=f)),
                    p=p,
                    include_archive=False
                    ), 
                    params.adaptative(ops.params.random.boolean(low=.2,high=.8, weighted=True, learning_rate=.1))
                ),
                crossover=ops.crossover.binomial(
                    params.adaptative(ops.params.lshade.normal(initial_value=cr))
                ),
                reparation=ops.reparation.middle_from_parent(),
                selection=ops.selection.elitist(),
            )
        ],
        stop_condition=stop_condition,
        archive=ops.archive.fixed(round(popsize*r_arc)),
        params=params,
    )
    return search(fit_fn, lb, ub, ndims)

def jso(problem:Benchmark, ndims=None, popsize=None, stop_condition=None, f=.3, cr=.8, h=5, p_max=.25, r_arc=2.6, seed=None):
    return _shade_variant(problem, ndims, popsize, stop_condition, f, cr, h, p_max,
                          r_arc, seed, ops.params.jso, ops.mutation.current_to_pbestw)


def ilshade(problem:Benchmark, ndims=None, popsize=None, stop_condition=None, f=.5, cr=.8, h=6, p_max=.2, r_arc=2.6, seed=None):
    return _shade_variant(problem, ndims, popsize, stop_condition, f, cr, h, p_max,
                          r_arc, seed, ops.params.ilshade, ops.mutation.current_to_pbest)


def _shade_variant(problem, ndims, popsize, stop_condition, f, cr, h, p_max,
                   r_arc, seed, param_rules, mutation):
    events = PubSub()
    fit_fn = problem.problem
    lb=problem.lb
    ub=problem.ub
    params = Params(events=events, memory=ops.params.ilshade.memory(h))
    p_min = p_max/2
    search = create_optimizer(
        seed=seed,
        events=events,
        init_strategy=ops.population.init.random_batch(popsize),
        resize_strategy=ops.population.lpsr(pmin=4),
        update_strategy=[
            UpdateMethod(
                mutation=mutation(
                    f=params.adaptative(param_rules.cauchy(initial_value=f)),
                    p=params.adaptative(ops.params.eval.linear(events=events,low=p_max, high=p_min)),
                    include_archive=True
                ),
                crossover=ops.crossover.binomial(
                    params.adaptative(param_rules.normal(initial_value=cr))
                ),
                reparation=ops.reparation.middle_from_parent(),
                selection=ops.selection.elitist(),
                accept_fitness_ties=True,
            )
        ],
        stop_condition=stop_condition,
        archive=ops.archive.fixed(round(popsize*r_arc)),
        params=params,
    )
    return search(fit_fn, lb, ub, ndims)

def get_stop_condition(ndims):
    return ops.stop_condition.max_evaluations(max_evals=ndims*10000)

def get_problems(fnames: str, ndims: int):
    fns =  CEC_PROBLEMS.keys() if not fnames else fnames.split(",")
    problems = {}
    for fn in fns:
        fname = fn.strip()
        if fname not in CEC_PROBLEMS:
            raise Exception(f"ERROR: Benchmark function {fname} does not exist")
        problem = CEC_PROBLEMS[fname]
        problems[fname] = cec_instance(problem, ndims, fname) 
    return problems


def get_algos(ndims: int): 
    return {
        "LSHADE_SPACMA": partial(
            lshade_spacma,
            ndims=ndims,
            popsize=18*ndims,
            f=.5,
            cr=.5,
            p=.11,
            h=5,
            r_arc=1.4,
            p_ensemble=.5, 
            learning_rate=.8,
            stop_condition=get_stop_condition(ndims)
        ),
        "NLSHADE": partial(
            nlshade,
            ndims=ndims,
            popsize=18*ndims, 
            f=.5, 
            cr=.5, 
            r_arc=2.6, 
            stop_condition=get_stop_condition(ndims)
        ), 
        "EBLSHADE": partial(
            eblshade, 
            ndims=ndims,
            popsize=18*ndims, 
            f=.5, 
            cr=.5, 
            h=5, 
            p=.11,
            r_arc=1.4,
            stop_condition=get_stop_condition(ndims)
        ),
        "ILSHADE": partial(
            ilshade, ndims=ndims, popsize=12 * ndims,
            stop_condition=get_stop_condition(ndims)
        ),
        "JSO": partial(
            jso,
            ndims=ndims,
            popsize=int(25*math.log(ndims)*math.sqrt(ndims)),
            f=.3, 
            cr=.8, 
            h=5,  
            p_max=.25, 
            r_arc=2.6,
            stop_condition=get_stop_condition(ndims)
        ),
        "IPOP_CMAES": partial(ipop_cmaes, ndims=ndims, stop_condition=get_stop_condition(ndims)), 
    }

def run_all_dimensions(fnames, filename, runs=51):
    for ndims in (10, 30, 50):
        schedule = Path(__file__).with_name(f"experiment_competitors_all_{ndims}d.json")
        Experiment(
            filename=filename,
            algos=get_algos(ndims),
            problems=get_problems(fnames, ndims),
            max_experiments=runs,
            ndims=ndims,
            seed_schedule=read_seed_schedule(schedule),
        ).run()


def main(argv):
    if len(argv) not in (2, 3):
        raise SystemExit("Usage: experiment_competitors.py FUNCTIONS NDIMS|all [PREFIX]")
    functions, ndims = argv[:2]
    prefix = argv[2] if len(argv) == 3 else "experiment_competitors"
    stem = f"{prefix}_{functions.replace(',', '_')}"
    fnames = None if functions == "all" else functions
    if ndims == "all":
        run_all_dimensions(fnames, Path(f"{stem}_all.csv"))
        return

    ndims = int(ndims)
    Experiment(
        filename=f"{stem}_{ndims}d.csv",
        ndims=ndims,
        algos=get_algos(ndims),
        problems=get_problems(fnames, ndims),
        max_experiments=51,
    ).run()


if __name__ == "__main__":
    main(sys.argv[1:])
