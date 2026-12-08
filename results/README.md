# Automatic Component-Wise Design of Differential Evolution Algorithms — Supplementary data

The two experiments answer different questions. CEC2017 measures how well the selected optimizers perform on independent validation runs. CEC2022 compares how efficiently four search strategies find good optimizer designs. Lower values are better in both experiments, but the metrics differ.

For a direct comparison of optimizers, start with [the CEC2017 median errors](cec2017_median_values.csv). For convergence curves or final design scores, use [the CEC2022 search histories](cec2022_results.csv).

## Experiment 1 — CEC2017 optimizer validation

The experiment covers 29 functions (F1 and F3–F30). The original numbering is preserved. AutoDE selected one optimizer per function using 10D and 30D instances. Validation used 51 independent runs per function and dimension, including 50D to test transfer to a dimension held out during design.

### Design records

[design_space.pybnf](design_space.pybnf) defines the grammar used to generate candidate optimizers. [cec2017_autode_train.csv](cec2017_autode_train.csv) contains one selected design per function (29 rows).

| Field | Meaning |
| --- | --- |
| `problem` | Function for which the optimizer was designed. |
| `genotype`, `phenotype` | Encoded design and its decoded optimizer definition, stored as text. |
| `error` | Design-stage root mean squared error (RMSE) of the selected optimizer. |
| `runtime(s)`, `runtime(g)` | Elapsed design time in seconds and the generation counter at termination. |
| `runtime(fes)` | Design evaluation counter. Divide by five to obtain the number of candidate designs evaluated. For example, 920 corresponds to 184 candidates. This counter does not measure individual benchmark objective calls. |
| `pinit`, `seed` | Initial search population size and design seed. |

### Validation records and seeds

| File | Rows | One row represents |
| --- | ---: | --- |
| [cec2017_autode_test_results.csv](cec2017_autode_test_results.csv) | 4,437 | One run of the optimizer selected for a function. |
| [cec2017_competitors_results.csv](cec2017_competitors_results.csv) | 26,622 | One run of one of six baseline optimizers. |
| [cec2017_median_values.csv](cec2017_median_values.csv) | 87 | Median errors for AUTO and five reported baselines at one function and dimension. |

In the AutoDE file, `algo=AUTO_F1` identifies the design for F1 and `problem=F1_10D` identifies its 10D validation instance. The baseline file stores `problem=F1` and `ndims=10` separately. Split the AutoDE problem label before combining the files.

Both run files record the run number (`no`), final solution vector (`solution`), raw objective value (`fit`) and validation seed (`seed`). Solution vectors can span multiple lines inside quoted fields. Use a CSV parser and read seeds as strings to avoid rounding large integers.

The [10D](cec2017_test_seeds_10d.json), [30D](cec2017_test_seeds_30d.json) and [50D](cec2017_test_seeds_50d.json) JSON files map each function to its ordered list of validation seeds. Match runs across algorithms by function, dimension and seed.

### Reproducing the median table

1. For each run of function Fi, subtract its known optimum, `100 × i`, from `fit`. For example, the optimum for F3 is 300.
2. Set errors with absolute value at most `1e-8` to zero. A value below the optimum by more than this tolerance indicates a data or labeling issue.
3. Group by dimension, function and algorithm. Take the median of the 51 corrected errors in each group.
4. Use `AUTO` for the function-specific AutoDE designs. The reported comparison excludes `ILSHADE`, which remains in the raw file. The remaining baseline labels map as follows.

| Raw label | Median table |
| --- | --- |
| `LSHADE_SPACMA` | `LSHADE-SPACMA` |
| `NLSHADE` | `N-L-SHADE` |
| `EBLSHADE` | `EBLSHADE` |
| `JSO` | `jSO` |
| `IPOP_CMAES` | `IPOP-CMA-ES` |

For a paired Wilcoxon signed-rank comparison at a given dimension, pair AUTO and the selected baseline by function. Each pair contains two medians calculated from the validation runs.

## Experiment 2 — CEC2022 design strategy comparison

[cec2022_results.csv](cec2022_results.csv) contains 2,098 generation records from 240 searches covering 12 functions, four approaches and five search seeds per function. Each search evaluates candidate designs jointly on 10D and 20D instances.

| `approach` | Search strategy |
| --- | --- |
| `random` | Random sampling from the grammar. |
| `psge_fixed` | Fixed population. Retained elites occupy slots in the next population. |
| `psge_conventional_shrinkage` | Decreasing population. Retained elites occupy slots within the reduced population target. |
| `psge_proposed_shrinkage` | Decreasing offspring batch. Elites are retained in addition to the scheduled offspring. |

A search is identified by `problem`, `approach` and `search_seed`. The same seeds are used across approaches for each problem.

| Field | Meaning |
| --- | --- |
| `dimensions` | The quoted value `"10,20"` lists both design dimensions. |
| `training_runs` | Five repeated runs per candidate per dimension. These are separate from the five independent searches. |
| `generation` | Search step, starting at 0 for initialization. For random sampling, each step represents a batch. |
| `population_size` | Number of individuals in the recorded population. |
| `batch_size` | Number of newly evaluated candidates at this step. |
| `design_evaluations` | Cumulative candidate count, capped at 136 per search. |
| `best_rmse` | Lowest design-stage RMSE found through this step. |

Use `design_evaluations` on the horizontal axis to compare progress at equal cost. The final batch can be partial. Of the 240 searches, 191 reached the cap and 49 ended earlier. Filtering for exactly 136 evaluations would discard those 49 searches.

### Extracting final results with pandas

Run this example from the supplementary materials directory. It selects the last observation of each search, then gives each of the five searches equal weight in the per-function mean.

```python
import pandas as pd

history = pd.read_csv("cec2022_results.csv")
keys = ["problem", "approach", "search_seed"]
final = history.sort_values("generation").drop_duplicates(keys, keep="last")
assert len(final) == 240
assert final.groupby(["problem", "approach"]).size().eq(5).all()

mean_rmse = final.pivot_table(
    index="problem", columns="approach", values="best_rmse", aggfunc="mean"
)
mean_rmse = mean_rmse.sort_index(key=lambda labels: labels.str[1:].astype(int))
print(mean_rmse)
```
