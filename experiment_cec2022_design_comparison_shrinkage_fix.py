"""Rerun CEC2022 shrinkage with the paired baseline seeds from repetitions 1–5."""
import csv
from pathlib import Path

from experiment_cec2022_design_comparison import APPROACHES, OUTPUT, PROBLEMS, collect


def baseline_seeds(source):
    seeds = {}
    baselines = {"random", "psge_fixed"}
    observed = {problem: set() for problem in PROBLEMS}
    with source.open(newline="") as file:
        for row in csv.DictReader(file):
            problem, approach = row["problem"], row["approach"]
            if approach not in baselines or problem not in observed:
                continue
            seed = int(row["search_seed"])
            if seeds.setdefault(problem, seed) != seed:
                raise ValueError(f"{source}: conflicting baseline seeds for {problem}")
            observed[problem].add(approach)
    for problem, approaches in observed.items():
        if approaches != baselines:
            raise ValueError(f"{source}: missing baseline seed for {problem}")
    return seeds


def main(results_dir: Path = OUTPUT.parent):
    repetitions = []
    for run in range(1, 6):
        source = results_dir / f"cec2022_ioh_design_convergence{run}.csv"
        output = results_dir / f"cec2022_shrinkage_fix{run}.csv"
        repetitions.append((output, baseline_seeds(source)))

    for output, seeds in repetitions:
        collect(output, approaches={"psge_reduction": APPROACHES["psge_reduction"]},
                search_seeds=seeds)


if __name__ == "__main__":
    main()
