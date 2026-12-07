import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from joblib import parallel_config
import yaml

from autode.lpsge.psgewr import EvalFn, PSGEWR
from autode.lpsge.random_search import RandomSearch


def optimal_evaluation(phenotype, *, seed):
    return [0.0]


class DesignBudgetTests(unittest.TestCase):
    def test_exact_budget_including_initialization_and_optimal_candidates(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            grammar = root / 'grammar.pybnf'
            grammar.write_text('<start> ::= <choice>\n<choice> ::= a | b\n')
            config = root / 'parameters.yml'
            config.write_text(yaml.safe_dump(dict(
                GRAMMAR=str(grammar), GENERATIONS=0,
                MIN_TREE_DEPTH=3, MAX_TREE_DEPTH=6, TSIZE=2,
            )))
            for strategy, shrinking in ((PSGEWR, True), (PSGEWR, False), (RandomSearch, False)):
                for budget in (1, 4, 13):
                    with self.subTest(strategy=strategy.__name__, shrinking=shrinking, budget=budget):
                        rows = []
                        search = strategy(
                            EvalFn(optimal_evaluation, [0.0]), str(config),
                            popsize=4, pmin=2, elitesize=2, nruns=3, seed=42,
                            shrink_population=shrinking, max_design_evals=budget,
                            convergence_callback=rows.append,
                        )
                        with patch('autode.lpsge.psgewr.logger'), \
                                parallel_config(backend='sequential'), \
                                contextlib.redirect_stdout(io.StringIO()):
                            result = search.run()
                        self.assertEqual(result['num_evals'], budget * 3)
                        self.assertEqual(rows[-1]['design_evaluations'], budget)
                        self.assertEqual(sum(row['batch_size'] for row in rows), budget)
                        self.assertTrue(all(row['best_rmse'] == 0 for row in rows))
                        self.assertTrue(all(row['population_size'] <= (6 if shrinking else 4) for row in rows))
                        if budget > 4:
                            self.assertGreater(len(rows), 1)  # Ignores YAML's 0 generations.
                            if not shrinking:
                                self.assertEqual(rows[-1]['batch_size'], 1)  # Partial final batch.

    def test_inferred_horizon_preserves_original_reduction_schedule(self):
        for budget in (21, 37, 160, 204):
            with self.subTest(budget=budget):
                search = PSGEWR(EvalFn(optimal_evaluation, [0.0]), None,
                                20, pmin=4, max_design_evals=budget)
                expected = next(generations for generations in range(1, budget) if
                                20 + sum(max(4, round(20 * (1 - g / generations)))
                                         for g in range(1, generations)) >= budget)
                search._max_g = search._infer_max_generations()
                self.assertEqual(search._max_g, expected)
                for g in range(1, expected):
                    search._g = g
                    self.assertEqual(search._get_gen_pop_def(),
                                     (max(4, round(20 * (1 - g / expected))), 2))

    def test_elites_match_fixed_and_shrinking_budget_horizons(self):
        for shrinking, horizon in ((False, 8), (True, 14)):
            search = PSGEWR(EvalFn(optimal_evaluation, [0.0]), None,
                            20, pmin=4, elitesize=2, max_design_evals=146,
                            shrink_population=shrinking)
            self.assertEqual(search._infer_max_generations(), horizon)

    def test_section_iv_d_reference_counts_and_generation_indexing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            grammar = root / 'grammar.pybnf'
            grammar.write_text('<start> ::= <choice>\n<choice> ::= a | b\n')
            config = root / 'parameters.yml'
            config.write_text(yaml.safe_dump(dict(
                GRAMMAR=str(grammar), GENERATIONS=15,
                MIN_TREE_DEPTH=3, MAX_TREE_DEPTH=6, TSIZE=2,
            )))
            for shrinking, budget in ((True, 136), (False, 272)):
                rows = []
                search = PSGEWR(
                    EvalFn(optimal_evaluation, [0.0]), str(config),
                    popsize=20, pmin=4, elitesize=2, nruns=1, seed=42,
                    max_design_evals=budget, shrink_population=shrinking,
                    convergence_callback=rows.append,
                )
                with patch('autode.lpsge.psgewr.logger'), parallel_config(backend='sequential'), \
                        contextlib.redirect_stdout(io.StringIO()):
                    result = search.run()
                self.assertEqual(search._max_g, 13 if shrinking else 15)
                batches = ([20, 18, 17, 15, 14, 12, 11, 9, 8, 6, 5, 1]
                           if shrinking else [20] + [18] * 14)
                self.assertEqual([r['generation'] for r in rows], list(range(len(batches))))
                self.assertEqual([r['batch_size'] for r in rows], batches)
                self.assertEqual([r['population_size'] for r in rows],
                                 [20] + [batch + 2 for batch in batches[1:]])
                self.assertEqual(result['num_evals'], budget)
        fixed = PSGEWR(EvalFn(optimal_evaluation, [0.0]), None, 20,
                      elitesize=2, max_design_evals=136, shrink_population=False)
        self.assertEqual(fixed._infer_max_generations(), 8)  # Seven full + partial eighth.

    def test_evaluation_returns_infinity_without_running_after_budget(self):
        evaluate = Mock(return_value=[1.0])
        search = PSGEWR(EvalFn(evaluate, [0.0]), None, 4,
                        nruns=2, max_design_evals=4)
        search._numevals = 0
        search._eval_seeds = [10, 20]
        self.assertEqual(search._evaluate('candidate', 8), float('inf'))
        evaluate.assert_not_called()
        self.assertEqual(search._reduce_fitness([float('inf')]), [float('inf')])
        self.assertEqual(search._evaluate('candidate', 6), [[1.0], [1.0]])
        self.assertEqual(evaluate.call_count, 2)
        evaluate.reset_mock()
        search._numevals = 8
        self.assertEqual(search._evaluate('candidate', 0), float('inf'))
        evaluate.assert_not_called()

    def test_invalid_budgets(self):
        for budget in (0, -1, 2.5, True):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                PSGEWR(EvalFn(optimal_evaluation, [0.0]), None, 4, max_design_evals=budget)


if __name__ == '__main__':
    unittest.main()
