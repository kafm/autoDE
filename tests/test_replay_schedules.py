import csv
import json
import tempfile
import unittest
from pathlib import Path

from experiment_autode import validation_schedule, prepare_training_seeds
from experiment_cec2022_design_comparison import APPROACHES, PROBLEMS, published_schedules


class ReplayTests(unittest.TestCase):
    def test_generated_schedule_is_shared_and_extended(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = Path(validation_schedule(10, ["F1"], 2, directory=root))
            first = json.loads(path.read_text())
            validation_schedule(10, ["F1", "F3"], 3, directory=root)
            saved = json.loads(path.read_text())
            self.assertEqual(saved["F1"][:2], first["F1"])
            self.assertEqual(len(saved["F3"]), 3)

    def test_replay_requires_inputs_and_preserves_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                validation_schedule(10, ["F1"], 1, root)
            source = root / "cec2017_test_seeds_10d.json"
            source.write_text('{"F1": [17933895206330491426]}')
            self.assertEqual(validation_schedule(10, ["F1"], 1, root), str(source))
            with self.assertRaises(ValueError):
                validation_schedule(10, ["F1"], 2, root)
            training = root / "cec2017_autode_train.csv"
            training.write_text("problem,seed\nF1,42\n")
            prepare_training_seeds(root / "trial", ["F1"], root)
            self.assertEqual(json.loads((root / "trial_train.json").read_text()), {"F1": [42]})
            training.write_text("problem,seed\nF1,43\n")
            with self.assertRaises(ValueError):
                prepare_training_seeds(root / "trial", ["F1"], root)

    def test_replay_pairs_five_search_seeds_across_approaches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "cec2022_results.csv"
            with source.open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["problem", "search_seed", "approach"])
                for problem in PROBLEMS:
                    for seed in range(5):
                        for approach in APPROACHES:
                            writer.writerow([problem, seed, approach])
            self.assertEqual(published_schedules(root), [dict.fromkeys(PROBLEMS, i) for i in range(5)])
            source.write_text("\n".join(source.read_text().splitlines()[:-1]))
            with self.assertRaises(ValueError):
                published_schedules(root)
