import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import experiment_autode_10d_test as runner


class Frozen10DTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.training = self.root / "train.csv"
        with self.training.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["problem", "phenotype"])
            writer.writerows([["F1", "frozen F1"], ["F3", "frozen F3"]])
        self.seeds = self.root / "competitors.json"
        self.seeds.write_text(json.dumps({"F1": [2**63 + 1, 22], "F3": [33, 44]}))

    def test_frozen_phenotypes_seed_pairing_and_resume(self):
        original = self.training.read_bytes(), self.seeds.read_bytes()
        phenotypes, schedule = runner.load_inputs(self.training, self.seeds, ["F1", "F3"], 2)
        output = self.root / "test.csv"
        with patch.object(runner, "run_auto_de", return_value=([0.] * 10, 100.)) as evaluate:
            runner.evaluate_10d(phenotypes, schedule, output, 2)
            runner.evaluate_10d(phenotypes, schedule, output, 2)
        self.assertEqual(evaluate.call_count, 4)
        self.assertEqual([(call.args[0], call.args[1].seed, call.args[1].ndims)
                          for call in evaluate.call_args_list],
                         [("frozen F1", 2**63 + 1, 10), ("frozen F1", 22, 10),
                          ("frozen F3", 33, 10), ("frozen F3", 44, 10)])
        with output.open(newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 4)
        self.assertEqual({row["problem"] for row in rows}, {"F1_10D", "F3_10D"})
        self.assertEqual({row["algo"] for row in rows}, {"AUTO_F1", "AUTO_F3"})
        self.assertEqual(int(rows[0]["seed"]), 2**63 + 1)
        self.assertEqual((self.training.read_bytes(), self.seeds.read_bytes()), original)

    def test_invalid_inputs_rejected(self):
        for problems, runs in [(["F4"], 2), (["F1"], 3), (["F1"], 0), (["F1", "F1"], 2)]:
            with self.subTest(problems=problems, runs=runs), self.assertRaises(ValueError):
                runner.load_inputs(self.training, self.seeds, problems, runs)

    def test_dry_run_does_not_write_or_evaluate(self):
        output = self.root / "test.csv"
        with patch.object(runner, "run_auto_de") as evaluate:
            runner.main(["F1,F3", "--train-csv", str(self.training),
                         "--seed-file", str(self.seeds), "--output", str(output),
                         "--runs", "2", "--dry-run"])
            evaluate.assert_not_called()
        self.assertFalse(output.exists())
        self.assertFalse(output.with_suffix(".json").exists())


if __name__ == "__main__":
    unittest.main()
