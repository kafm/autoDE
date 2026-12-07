"""Collect outer design-search convergence. Configure below, then run this file.

Generation 0 is initialization. Each subsequent generation evaluates a new
batch; best_rmse includes that batch. The design budget includes initialization.
Each function has one training set containing its 10D and 20D instances.
Fitness is joint RMSE across five runs on each instance (10 DE runs per design).
No statistical analysis or plotting is performed. Completed searches are preserved; unfinished searches restart with their saved seed.
Each search stops after recording a generation whose best RMSE is zero.
"""
from __future__ import annotations

import argparse
import csv
import secrets
from pathlib import Path

import numpy as np
from joblib import parallel_config

from autode.lpsge.auto_de import search_optimizer
from cec2022 import CEC2022_PROBLEMS


ROOT = Path(__file__).resolve().parent

# Experiment configuration: no command-line arguments are needed.
DIMENSIONS = (10, 20)
PROBLEMS = tuple(f"F{i}" for i in range(1, 13))
MASTER_SEED = secrets.randbits(32)
TRAINING_RUNS = 5
MAX_DESIGN_EVALS = 136  # Section IV-D example; includes initialization.
PARAMETERS_FILE = ROOT / "autode" / "standard.yml"
OUTPUT = ROOT / "results" / "cec2022_ioh_design_convergence.csv"
APPROACHES = {
    "psge_conventional_shrinkage": {"population": 20, "minimum_population": 4},
    "psge_proposed_shrinkage": {"population": 20, "minimum_population": 4},
    "psge_fixed": {"population": 20, "minimum_population": 20},
    "random": {"population": 20, "minimum_population": 20},
}
ELITES = 2
# Candidate algorithms retain the CEC2022 factory's 10,000 * D evaluation limit
# and stop at the known optimum. CMA and the generated DE design space are unchanged.
FIELDS = (
    "approach", "problem", "dimensions", "training_runs", "search_seed", "generation",
    "population_size", "batch_size", "design_evaluations", "best_rmse",
)


class _OptimalFound(Exception):
    """Stop the current search through its convergence callback."""


def collect(output=OUTPUT, *, approaches=None, search_seeds=None):
    if approaches is None:
        approaches = APPROACHES
    if TRAINING_RUNS < 1 or not DIMENSIONS or not PROBLEMS:
        raise ValueError("Select problems, dimensions, and at least one training run")
    for name, config in approaches.items():
        if name not in APPROACHES:
            raise ValueError(f"Unknown approach: {name}")
        if (config["population"] < 1
                or not 1 <= config["minimum_population"] <= config["population"]):
            raise ValueError(f"Invalid search configuration: {name}")
    if any(dim not in (10, 20) for dim in DIMENSIONS):
        raise ValueError("Use 10D and/or 20D")
    if any(name not in CEC2022_PROBLEMS for name in PROBLEMS):
        raise ValueError("Unknown CEC2022 problem")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    saved_seeds = {} if search_seeds is None else {name: search_seeds[name] for name in PROBLEMS}
    completed = set()
    if output.exists():
        with output.open(newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != list(FIELDS):
                raise ValueError("Existing convergence CSV has incompatible columns")
            rows = list(reader)
        histories = {}
        for row in rows:
            if (row["dimensions"] != ",".join(map(str, DIMENSIONS))
                    or int(row["training_runs"]) != TRAINING_RUNS):
                raise ValueError("Existing convergence CSV has incompatible training settings")
            seed = int(row["search_seed"])
            if saved_seeds.setdefault(row["problem"], seed) != seed:
                raise ValueError("Existing convergence CSV has inconsistent seeds")
            # Historical comparison and proposed-only rerun files shared one label.
            if row["approach"] == "psge_reduction":
                row["approach"] = (
                    "psge_proposed_shrinkage" if output.name.startswith("cec2022_shrinkage_fix")
                    else "psge_conventional_shrinkage"
                )
            histories[(row["problem"], row["approach"])] = row
        for key, last in histories.items():
            if (int(last["design_evaluations"]) >= MAX_DESIGN_EVALS
                    or float(last["best_rmse"]) == 0.0):
                completed.add(key)
        # The CSV cannot restore a population or RNG state. Restart incomplete
        # searches without duplicating their old generations.
        retained = [row for row in rows
                    if (row["problem"], row["approach"]) in completed]
        if len(retained) != len(rows):
            temporary = output.with_suffix(output.suffix + ".tmp")
            with temporary.open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(retained)
            temporary.replace(output)
    needs_header = not output.exists() or output.stat().st_size == 0
    with output.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if needs_header:
            writer.writeheader()
        file.flush()
        for name in PROBLEMS:
            seed = saved_seeds.get(name)
            if seed is None:
                seed = int(np.random.SeedSequence(
                    [MASTER_SEED, int(name[1:])]
                ).generate_state(1)[0])
            for approach, config in approaches.items():
                if (name, approach) in completed:
                    print(f"Skipping completed {approach}: {name}", flush=True)
                    continue
                problems = [CEC2022_PROBLEMS[name](ndims=dim) for dim in DIMENSIONS]
                def emit(row):
                    writer.writerow(dict(approach=approach, problem=name,
                                         dimensions=",".join(map(str, DIMENSIONS)),
                                         training_runs=TRAINING_RUNS, search_seed=seed, **row))
                    file.flush()
                    if row["best_rmse"] == 0.0:
                        raise _OptimalFound
                print(f"Running {approach}: {name}, instances={DIMENSIONS}, seed={seed}", flush=True)
                # Use the same entry point as Experiment._train. Search
                # parameters come from the existing YAML configuration.
                with parallel_config(backend="sequential"):
                    try:
                        search_optimizer(
                            problems=problems,
                            parameters_file=str(PARAMETERS_FILE),
                            popsize=config["population"],
                            pmin=config["minimum_population"],
                            nruns=TRAINING_RUNS,
                            elitesize=ELITES,
                            seed=seed,
                            max_design_evals=MAX_DESIGN_EVALS,
                            shrink_population=approach in (
                                "psge_conventional_shrinkage", "psge_proposed_shrinkage"
                            ),
                            include_elites_in_shrink_cnt=approach == "psge_conventional_shrinkage",
                            convergence_callback=emit,
                            search_strategy="random" if approach == "random" else "psge",
                        )
                    except _OptimalFound:
                        print(f"Optimal design found for {approach}: {name}; search stopped.", flush=True)
    print(f"Convergence data saved to {output}")


def published_schedules(directory):
    """Recover the five paired searches per problem in CSV encounter order."""
    by_problem = {problem: {} for problem in PROBLEMS}
    with (directory / "cec2022_results.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            seeds = by_problem[row["problem"]]
            seeds.setdefault(int(row["search_seed"]), set()).add(row["approach"])
    for problem, seeds in by_problem.items():
        if len(seeds) != 5 or any(methods != set(APPROACHES) for methods in seeds.values()):
            raise ValueError(f"Expected five paired search seeds for {problem}")
    return [dict(zip(PROBLEMS, values)) for values in zip(*by_problem.values())]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Compare four CEC2022 design strategies.")
    parser.add_argument("--supplementary", type=Path, help="Replay all five journal seed schedules")
    args = parser.parse_args(argv)
    if args.supplementary is None:
        collect()
    else:
        for run, seeds in enumerate(published_schedules(args.supplementary), 1):
            collect(OUTPUT.with_name(f"cec2022_published_{run}.csv"), search_seeds=seeds)


if __name__ == "__main__":
    main()
