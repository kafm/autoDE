from typing import List, Tuple

import argparse
import csv
import json
import os
from pathlib import Path

from autode.experiment.seeds import load_seed_schedule, read_seed_schedule
from autode.lpsge import Experiment, ExperimentProblems, ProblemInstance
from autode.core.stop_condition import StopCondition
from cec2017.functions import *

CEC_PROBLEMS = {
    "F1": (f1, 100.0),
    "F3": (f3, 300.0),
    "F4": (f4, 400.0),
    "F5": (f5, 500.0),
    "F6": (f6, 600.0),
    "F7": (f7, 700.0),
    "F8": (f8, 800.0),
    "F9": (f9, 900.0),
    "F10": (f10, 1000.0),
    "F11": (f11, 1100.0),
    "F12": (f12, 1200.0),
    "F13": (f13, 1300.0),
    "F14": (f14, 1400.0),
    "F15": (f15, 1500.0),
    "F16": (f16, 1600.0),
    "F17": (f17, 1700.0),
    "F18": (f18, 1800.0),
    "F19": (f19, 1900.0),
    "F20": (f20, 2000.0),
    "F21": (f21, 2100.0),
    "F22": (f22, 2200.0),
    "F23": (f23, 2300.0),
    "F24": (f24, 2400.0),
    "F25": (f25, 2500.0),
    "F26": (f26, 2600.0),
    "F27": (f27, 2700.0),
    "F28": (f28, 2800.0),
    "F29": (f29, 2900.0),
    "F30": (f30, 3000.0),
}

def cec_instance(problem: Tuple[callable, float], ndims: int, name: str)->ProblemInstance:
    fn,bias = problem
    return ProblemInstance(
        problem=fn,
        ndims=ndims, 
        name=name,
        stop_condition=StopCondition(
            max_evals=ndims*10000, 
            callback=lambda ctx: (ctx.best()[1] - bias) <= 0
        ),
        lb=-100, 
        ub=100,
        global_optimum=bias
    )

def get_problems(fnames: str, train_ndims: List[int], test_ndims: List[int]):
    fns =  CEC_PROBLEMS.keys() if not fnames else fnames.split(",")
    problems = {}
    for fn in fns:
        fname = fn.strip()
        if fname not in CEC_PROBLEMS:
            raise Exception(f"ERROR: Benchmark function {fname} does not exist")
        problem = CEC_PROBLEMS[fname]
        problems[fname] = ExperimentProblems(
            train=[cec_instance(problem, dim, fname) for dim in train_ndims],
            test=[cec_instance(problem, dim, fname) for dim in test_ndims],
        )
    return problems

__location__ = os.path.realpath(
        os.path.join(os.getcwd(), os.path.dirname(__file__))
)

train_ndims = [10, 30]
test_ndims = [10, 30, 50]
parameters_file = os.path.join(__location__, "autode", "standard.yml")
nruns = 5
popsize = 20
elitesize = 2
pmin = 4


def validation_schedule(dim, problems, runs, supplementary=None, directory=Path(".")):
    """Share one schedule per dimension across AUTO and all baselines."""
    if supplementary is None:
        path = directory / f"experiment_competitors_all_{dim}d.json"
        load_seed_schedule(path, problems, runs)
    else:
        path = supplementary / f"cec2017_test_seeds_{dim}d.json"
        seeds = read_seed_schedule(path)
        for problem in problems:
            if len(seeds.get(problem, [])) < runs:
                raise ValueError(f"{path} needs {runs} seeds for {problem}")
    return str(path)


def prepare_training_seeds(name, problems, supplementary):
    with (supplementary / "cec2017_autode_train.csv").open(newline="") as file:
        seeds = {row["problem"]: [int(row["seed"])] for row in csv.DictReader(file)}
    if not set(problems).issubset(seeds):
        raise ValueError("Missing published training seeds")
    path = Path(f"{name}_train.json")
    if path.exists():
        if read_seed_schedule(path) != seeds:
            raise ValueError(f"Conflicting training schedule in {path}")
    else:
        path.write_text(json.dumps(seeds, indent=2) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Design and validate CEC2017 optimizers.")
    parser.add_argument("functions", help="all or comma-separated names such as F1,F3")
    parser.add_argument("--supplementary", type=Path, help="Journal data directory")
    args = parser.parse_args(argv)
    fnames = args.functions
    problems = get_problems(None if fnames == "all" else fnames, train_ndims, test_ndims)
    name = "experiment_autode_" + fnames.replace(",", "_")
    test_seed_files = {
        dim: validation_schedule(dim, problems, 51, args.supplementary)
        for dim in test_ndims
    }
    if args.supplementary is not None:
        name += "_published"
        prepare_training_seeds(name, problems, args.supplementary)

    Experiment(
        name=name,
        problems=problems,
        parameters_file=parameters_file,
        popsize=popsize,
        max_experiments=51,
        pmin=pmin,
        elitesize=elitesize,
        rmethod="kruns",
        nruns=nruns,
        test_seed_file=test_seed_files,
    ).run()


if __name__ == "__main__":
    main()
