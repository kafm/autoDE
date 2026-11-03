"""Evaluate frozen training phenotypes at 10D using competitor test seeds."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path

from autode.experiment.experiment import Experiment as EvaluationExperiment
from autode.experiment.seeds import read_seed_schedule
from autode.lpsge.auto_de import run_auto_de
from experiment_autode import CEC_PROBLEMS, cec_instance


ROOT = Path(__file__).resolve().parent


def load_inputs(training_csv, seed_file, problems=None, runs=51):
    """Validate all requested phenotypes and seeds before writing any results."""
    if runs < 1:
        raise ValueError("runs must be positive")
    phenotypes = {}
    with open(training_csv, newline="") as file:
        reader = csv.DictReader(file)
        if not {"problem", "phenotype"}.issubset(reader.fieldnames or []):
            raise ValueError("Training CSV requires problem and phenotype columns")
        for row in reader:
            name, phenotype = row["problem"], row["phenotype"]
            if name in phenotypes:
                raise ValueError(f"Multiple training phenotypes for {name}")
            if not phenotype or not phenotype.strip():
                raise ValueError(f"Missing training phenotype for {name}")
            phenotypes[name] = phenotype
    selected = list(CEC_PROBLEMS) if problems is None else list(problems)
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("Select at least one problem without duplicates")
    seeds = read_seed_schedule(seed_file)
    schedule = {}
    for name in selected:
        if name not in CEC_PROBLEMS or name not in phenotypes:
            raise ValueError(f"Missing benchmark or saved phenotype for {name}")
        if name not in seeds or len(seeds[name]) < runs:
            raise ValueError(f"Competitor schedule requires {runs} seeds for {name}")
        values = seeds[name][:runs]
        if len(set(values)) != len(values):
            raise ValueError(f"Duplicate evaluation seeds for {name}")
        schedule[f"{name}_10D"] = values
    return {name: phenotypes[name] for name in selected}, schedule


def evaluate_10d(phenotypes, schedule, output, runs=51):
    """Append/resume each frozen phenotype on its own benchmark problem."""
    for name, phenotype in phenotypes.items():
        key = f"{name}_10D"
        problem = cec_instance(CEC_PROBLEMS[name], 10, name)

        def evaluate(instance, *, seed, frozen_phenotype=phenotype):
            return run_auto_de(frozen_phenotype, replace(instance, seed=seed))

        EvaluationExperiment(
            filename=str(output),
            algos={f"AUTO_{name}": evaluate},
            problems={key: problem},
            max_experiments=runs,
            seed_schedule={key: schedule[key]},
            resume_by_pair=True,
        ).run()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("problems", nargs="?", default="all",
                        help="Comma-separated problem names, or all (default)")
    parser.add_argument("--train-csv", type=Path,
                        default=ROOT / "experiment_autode_all_train.csv")
    parser.add_argument("--seed-file", type=Path,
                        default=ROOT / "experiment_competitors_all_10d.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "experiment_autode_all_10d_test.csv")
    parser.add_argument("--runs", type=int, default=51)
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate inputs and print the plan without running or writing")
    args = parser.parse_args(argv)
    if args.output.suffix.lower() != ".csv":
        parser.error("--output must be a CSV path")
    protected = {args.train_csv.resolve(), args.seed_file.resolve(),
                 ROOT / "experiment_competitors_all_10d.csv",
                 ROOT / "experiment_autode_all_test.csv"}
    if args.output.resolve() in protected or args.output.with_suffix(".json").resolve() in protected:
        parser.error("Output must be separate from training, competitor and existing combined test data")
    selected = None if args.problems == "all" else [name.strip() for name in args.problems.split(",")]
    phenotypes, schedule = load_inputs(args.train_csv, args.seed_file, selected, args.runs)
    print(f"Frozen phenotypes: {len(phenotypes)}; runs each: {args.runs}; "
          f"total evaluations: {len(phenotypes) * args.runs}")
    print(f"10D budget: 100000 fitness evaluations per run; output: {args.output}")
    if not args.dry_run:
        evaluate_10d(phenotypes, schedule, args.output, args.runs)


if __name__ == "__main__":
    main()
