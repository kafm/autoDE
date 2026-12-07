# Automatic Component-Wise Design of Differential Evolution Algorithms

This repository accompanies *Automatic Component-Wise Design of Differential Evolution Algorithms: A Validation Study*. AutoDE uses Probabilistic Structured Grammatical Evolution (PSGE) to assemble optimizers from the [design grammar](autode/grammar.pybnf). The [search configuration](autode/standard.yml) defines the PSGE parameters.

You can run independent experiments with this repository alone. To repeat the paper's seed schedules, download the supplementary materials from the journal and follow [Replaying the published experiments](#replaying-the-published-experiments).

## Installation and quick check

Use Git and CPython 3.14 on a Unix-like system. The development environment used Python 3.14.7 on Apple Silicon macOS. Run all commands from the repository root so the grammar path resolves correctly. Installation requires access to PyPI and GitHub.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m unittest discover -s tests
```

The tests use small budgets and simulated evaluations. They do not require the journal files. The requirements cover the experiment scripts and tests. The standalone PyTorch and SQLAlchemy utilities under `autode/sge/utilities/` have separate optional dependencies.

## Independent experiments

### CEC2017 — design and validation

Start with one function, or replace `F1` with a comma-separated list such as `F1,F3` or with `all`. These commands run the full study budgets for the selected functions.

```bash
python experiment_autode.py F1
python experiment_competitors.py F1 all
```

AutoDE selects one optimizer per function using 10D and 30D instances. Validation uses 51 runs at each of 10D, 30D and the held-out 50D. The baseline runner's second argument selects a dimension (`10`, `30`, `50`) or all three (`all`). The study covers F1 and F3–F30. The raw baseline output also includes ILSHADE, which is excluded from the reported comparison.

The first runner generates validation seeds in `experiment_competitors_all_<dimension>d.json`. Both runners reuse these schedules in the same output directory. Start the runners sequentially to avoid concurrent writes. AutoDE saves its design seeds separately in `experiment_autode_<functions>_train.json`.

AutoDE writes training records and validation results to files ending in `_train.csv` and `_test.csv`. The combined baseline run writes `experiment_competitors_<functions>_all.csv`. Rerun the same command to resume. Keep the CSV and JSON files together. For an independent repetition, use a clean working copy without previous outputs.

### CEC2022 — design strategy comparison

```bash
python experiment_cec2022_design_comparison.py
```

This runs one repetition across 12 functions with a shared search seed per function across all four approaches. New runs generate seeds automatically. The runner resumes from `results/cec2022_ioh_design_convergence.csv`, preserving completed searches and restarting interrupted searches with their recorded seeds.

| Approach | Treatment of elites |
| --- | --- |
| `psge_conventional_shrinkage` | The decreasing population target includes retained elites. |
| `psge_proposed_shrinkage` | The decreasing target counts offspring. Elites are added separately. |
| `psge_fixed` | Elites occupy slots in a fixed population. |
| `random` | Candidates are sampled independently from the grammar. |

CEC2022 uses IOH. Each design is scored jointly at 10D and 20D with five runs per dimension. The cap of 136 candidate designs includes initialization (generation 0). The last batch may be partial, and a zero RMSE ends the search early. Use each search's last recorded row when comparing final scores.

## Replaying the published experiments

Extract the journal supplement to a separate directory. Set `DATA` to the folder directly containing the CSV and JSON files. The runners read those files without modifying them.

```bash
DATA="/path/to/Supplementary_Materials"
python experiment_autode.py all --supplementary "$DATA"
python experiment_competitors.py all all --supplementary "$DATA"
python experiment_cec2022_design_comparison.py --supplementary "$DATA"
```

| Input from the journal | Purpose |
| --- | --- |
| `cec2017_autode_train.csv` | Supplies the design seed for each function. AutoDE repeats the design search. |
| `cec2017_test_seeds_10d.json`, `cec2017_test_seeds_30d.json`, `cec2017_test_seeds_50d.json` | Supply the ordered validation schedules for AutoDE and the baselines. |
| `cec2022_results.csv` | Supplies five distinct search seeds per function, each shared by all four approaches. |

Published-seed runs use separate filenames containing `_published`. CEC2022 writes `results/cec2022_published_1.csv` through `results/cec2022_published_5.csv` in seed encounter order. Match records by function, approach and search seed. Missing required journal inputs cause an error.

Full replay is computationally expensive. CEC2017 design alone took about 41 hours in the study. For analysis without rerunning optimization, use the journal's raw results, median errors and accompanying README. Reusing seeds fixes the random schedules. Numerical results may vary with hardware and numerical libraries.
