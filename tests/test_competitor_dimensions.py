import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import experiment_competitors as competitors


class CompetitorDimensionTests(unittest.TestCase):
    def test_combined_run_resumes_partial_dimension_and_reuses_seeds(self):
        seen = []
        def search(problem, seed):
            seen.append((problem.ndims, seed))
            if len(seen) == 4:
                raise InterruptedError()
            return [0] * problem.ndims, 600

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            competitors, "get_algos", return_value={"A": search, "B": search}
        ):
            for dim in (10, 30, 50):
                schedule = Path(tmp) / f"experiment_competitors_all_{dim}d.json"
                schedule.write_text('{"F6": [%d]}' % (1000 + dim))
            filename = Path(tmp) / "test.csv"
            with self.assertRaises(InterruptedError):
                competitors.run_all_dimensions("F6", filename, runs=1)
            competitors.run_all_dimensions("F6", filename, runs=1)
            competitors.run_all_dimensions("F6", filename, runs=1)
            self.assertEqual(len(seen), 7)
            with filename.open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([(int(r["ndims"]), r["algo"]) for r in rows],
                             [(d, a) for d in (10, 30, 50) for a in ("A", "B")])
            for row in rows:
                schedule = Path(tmp).joinpath(
                    f"experiment_competitors_all_{row['ndims']}d.json"
                )
                self.assertEqual(int(row["seed"]), competitors.read_seed_schedule(schedule)["F6"][0])

    def test_csv_without_ndims_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "experiment_competitors_F6_30d.csv"
            original = "no,algo,problem,solution,fit,seed\n1,A,F6,[],600,11\n"
            path.write_text(original)
            path.with_suffix(".json").write_text('{"F6":[11]}')
            with self.assertRaisesRegex(ValueError, "expected .*ndims"):
                competitors.Experiment(path, {}, {"F6": None}, max_experiments=1, ndims=30).run()
            self.assertEqual(path.read_text(), original)

    def test_cli_preserves_filename_pattern(self):
        with patch.object(competitors, "run_all_dimensions") as run:
            competitors.main(["all", "all"])
            run.assert_called_once_with(None, Path("experiment_competitors_all_all.csv"), supplementary=None)
            competitors.main(["F6,F10", "all", "trial"])
            run.assert_called_with("F6,F10", Path("trial_F6_F10_all.csv"), supplementary=None)
