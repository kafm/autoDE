import csv
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import experiment_cec2022_design_comparison as runner
import autode.lpsge.psgewr as psgewr
import autode.sge.grammar as grammar


class ConvergenceTests(unittest.TestCase):
    def test_optimal_stops_each_search_and_keeps_final_csv_row(self):
        approaches = {name: dict(population=6, minimum_population=4)
                      for name in runner.APPROACHES}
        for optimum_in_initial_population in (True, False):
            with self.subTest(initial=optimum_in_initial_population), tempfile.TemporaryDirectory() as folder:
                def evaluate(search, individuals):
                    fitness = 0.0 if optimum_in_initial_population or search._numevals else 1.0
                    for individual in individuals:
                        mapping = [0 for _ in individual['genotype']]
                        grammar.mapping(individual['genotype'], mapping)
                        individual.update(fitness=fitness, mapping_values=mapping)
                        search._numevals += search._nruns

                output = Path(folder) / 'optimal.csv'
                with patch.multiple(runner, APPROACHES=approaches, PROBLEMS=('F1',),
                                    DIMENSIONS=(10, 20), TRAINING_RUNS=5,
                                    MAX_DESIGN_EVALS=136, MASTER_SEED=2022), \
                        patch.object(psgewr.PSGEWR, '_evaluate_all', evaluate), \
                        patch('autode.lpsge.psgewr.logger'):
                    runner.collect(output)
                with output.open() as file:
                    rows = list(csv.DictReader(file))
                for approach in approaches:
                    selected = [row for row in rows if row['approach'] == approach]
                    self.assertEqual(len(selected), 1 if optimum_in_initial_population else 2)
                    self.assertEqual(float(selected[-1]['best_rmse']), 0.0)
                    self.assertLess(int(selected[-1]['design_evaluations']), 19)

    def test_partial_search_restarts_with_saved_seed(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'partial.csv'
            with output.open('w', newline='') as file:
                writer = csv.DictWriter(file, fieldnames=runner.FIELDS)
                writer.writeheader()
                writer.writerow(dict(approach='random', problem='F3',
                    dimensions='10,20', training_runs=5, search_seed=123,
                    generation=0, population_size=20, batch_size=20,
                    design_evaluations=20, best_rmse=1.0))
            def search(**kwargs):
                kwargs['convergence_callback'](dict(generation=0,
                    population_size=20, batch_size=20,
                    design_evaluations=136, best_rmse=1.0))
            with patch.multiple(runner, PROBLEMS=('F3',),
                    APPROACHES={'random': runner.APPROACHES['random']}), \
                    patch.object(runner, 'search_optimizer', side_effect=search) as mocked:
                runner.collect(output)
                self.assertEqual(mocked.call_args.kwargs['seed'], 123)
                runner.collect(output)
                self.assertEqual(mocked.call_count, 1)
            with output.open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['design_evaluations'], '136')

    def test_joint_instances_and_five_runs_determine_one_design_fitness(self):
        approaches = {name: dict(population=3, minimum_population=2)
                      for name in runner.APPROACHES}
        calls = []

        def evaluate(phenotype, problem):
            calls.append((problem.ndims, problem.seed))
            return problem.global_optimum + (3.0 if problem.ndims == 10 else 4.0)

        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'joint.csv'
            with patch.multiple(runner, APPROACHES=approaches, DIMENSIONS=(10, 20),
                                PROBLEMS=('F1',), TRAINING_RUNS=5, MAX_DESIGN_EVALS=3,
                                MASTER_SEED=2022), \
                    patch('autode.lpsge.psgewr.logger'), \
                    patch('autode.lpsge.auto_de.auto_de_eval', side_effect=evaluate), \
                    patch.object(runner, 'search_optimizer', wraps=runner.search_optimizer) as search:
                runner.collect(output)
            self.assertEqual(search.call_count, len(approaches))  # One search per approach, not per dimension.
            for call in search.call_args_list:
                self.assertEqual([p.ndims for p in call.kwargs['problems']], [10, 20])
                self.assertEqual(call.kwargs['nruns'], 5)
            self.assertEqual(len(calls), len(approaches) * 3 * 5 * 2)
            reference = calls[:10]
            self.assertEqual([dim for dim, _ in reference], [10, 20] * 5)
            self.assertEqual(len(set(seed for _, seed in reference)), 10)
            for offset in range(0, len(calls), 10):
                self.assertEqual(calls[offset:offset + 10], reference)
            with output.open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), len(approaches))
            for row in rows:
                self.assertEqual(row['dimensions'], '10,20')
                self.assertEqual(row['training_runs'], '5')
                self.assertEqual(row['design_evaluations'], '3')
                self.assertAlmostEqual(float(row['best_rmse']), math.sqrt((3**2 + 4**2) / 2))

    def test_generation_counts_budgets_seeds_and_best_so_far(self):
        # Cumulative candidate counts from the published full-budget runs.
        schedules = {
            'psge_conventional_shrinkage': [20, 37, 52, 66, 79, 90, 100, 109, 116, 122, 127, 130, 132, 134, 136],
            'psge_proposed_shrinkage': [20, 38, 55, 70, 84, 96, 107, 116, 124, 130, 135, 136],
            'psge_fixed': [20, 38, 56, 74, 92, 110, 128, 136],
            'random': [20, 40, 60, 80, 100, 120, 136],
        }
        self.assertEqual(set(runner.APPROACHES), set(schedules))
        seeds = []
        def evaluate(search, individuals):
            seeds.append(tuple(search._eval_seeds))
            for i, individual in enumerate(individuals):
                mapping = [0 for _ in individual['genotype']]
                grammar.mapping(individual['genotype'], mapping)
                individual['mapping_values'] = mapping
                individual['fitness'] = 1000.0 - search._numevals - i
                search._numevals += search._nruns
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'convergence.csv'
            with patch.multiple(runner, DIMENSIONS=(10,),
                                PROBLEMS=('F1',), TRAINING_RUNS=2, MAX_DESIGN_EVALS=136,
                                MASTER_SEED=2022), \
                    patch.object(psgewr.PSGEWR, '_evaluate_all', evaluate), \
                    patch('autode.lpsge.psgewr.logger'), \
                    patch.object(psgewr, 'independent_update', wraps=psgewr.independent_update) as update:
                runner.collect(output)
                self.assertEqual(update.call_count, 14 + 11 + 7)  # Random search never learns.
                runner.collect(output)
                self.assertEqual(update.call_count, 14 + 11 + 7)
            with output.open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), sum(map(len, schedules.values())))
            for approach, counts in schedules.items():
                selected = [r for r in rows if r['approach'] == approach]
                self.assertEqual([int(r['generation']) for r in selected], list(range(len(counts))))
                self.assertEqual([int(r['design_evaluations']) for r in selected], counts)
                fits = [float(r['best_rmse']) for r in selected]
                self.assertEqual(fits, sorted(fits, reverse=True))
            self.assertEqual(len(set(seeds)), 1)
            self.assertEqual(len(set(r['search_seed'] for r in rows)), 1)


if __name__ == '__main__':
    unittest.main()
