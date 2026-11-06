import unittest
from pathlib import Path
import os
import tempfile
from unittest.mock import patch

import ioh
import numpy as np

from cec2022 import CEC2022, CEC2022_PROBLEMS
from cec2022.cec2022 import cec2022_func
from cec2022 import cec2022 as reference


class CEC2022Tests(unittest.TestCase):
    def test_reference_files_are_reused_across_candidates_and_dimensions(self):
        reference._load_reference_file.cache_clear()
        try:
            with patch.object(reference.np, 'loadtxt', wraps=np.loadtxt) as load:
                ten = CEC2022(7, 10)
                population = np.random.default_rng(2022).uniform(-100, 100, (4, 10))
                first = ten(population)
                self.assertEqual(load.call_count, 3)
                CEC2022(7, 20)(np.zeros((4, 20)))
                self.assertEqual(load.call_count, 5)
                np.testing.assert_array_equal(ten(population), first)
                self.assertEqual(load.call_count, 5)
        finally:
            reference._load_reference_file.cache_clear()

    def test_all_supported_functions_and_dimensions(self):
        rng = np.random.default_rng(2022)
        for dim in (2, 10, 20):
            for num in range(1, 13):
                if dim == 2 and num in (6, 7, 8):
                    continue
                with self.subTest(dim=dim, function=num):
                    problem = CEC2022(num, dim)
                    optimum = np.loadtxt(Path(__file__).resolve().parents[1] /
                                         'cec2022' / 'input_data' / f'shift_data_{num}.txt')
                    if optimum.ndim == 2:
                        optimum = optimum[0]
                    optimum = optimum[:dim]
                    population = np.vstack((optimum, rng.uniform(-100, 100, (8, dim))))
                    batch = np.asarray(problem(population))
                    singles = np.array([float(problem(x)) for x in population])
                    self.assertEqual(batch.shape, (9,))
                    self.assertTrue(np.isfinite(batch).all())
                    np.testing.assert_allclose(batch, singles, rtol=2e-5, atol=0.01)
                    self.assertAlmostEqual(float(batch[0]), problem.BIASES[num], delta=0.02)
                    self.assertTrue((batch >= problem.BIASES[num] - 0.02).all())

    def test_numpy_integration_and_compatibility_wrapper(self):
        for dim in (2, 10, 20):
            population = np.random.default_rng(2022).uniform(-100, 100, (4, dim))
            for name, factory in CEC2022_PROBLEMS.items():
                num = int(name[1:])
                with self.subTest(function=name, dimension=dim):
                    if dim == 2 and num in (6, 7, 8):
                        with self.assertRaises(ValueError):
                            factory(ndims=dim)
                        continue
                    instance = factory(ndims=dim)
                    expected = ioh.get_problem(1000 + num, 1, dim, ioh.ProblemClass.CEC2022)
                    values = instance.problem(population)
                    self.assertIsInstance(values, np.ndarray)
                    np.testing.assert_array_equal(values, expected(population))
                    self.assertIsInstance(instance.problem(population[0]), float)
                    self.assertEqual(instance.problem(population[0]), values[0])
                    self.assertEqual(instance.global_optimum, expected.optimum.y)
        self.assertTrue(np.isfinite(cec2022_func(1).values(np.zeros((10, 1))).ObjFunc[0]))

    def test_reference_orientation_and_working_directory_independence(self):
        population = np.random.default_rng(2022).uniform(-100, 100, (3, 10))
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as folder:
            try:
                os.chdir(folder)
                for num in range(1, 13):
                    with self.subTest(function=num):
                        expected = np.array([reference.cec22_test_func(x, 10, 1, num)[0]
                                             for x in population])
                        actual = CEC2022(num, 10)(population)
                        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-8)
                        empty = CEC2022(num, 10)(np.empty((0, 10)))
                        self.assertEqual(empty.shape, (0,))
            finally:
                os.chdir(previous)

    def test_vectorized_matches_frozen_scalar_reference(self):
        fixture = Path(__file__).parent / 'fixtures' / 'cec2022_scalar_reference.npz'
        with np.load(fixture) as baseline:
            for key in baseline.files:
                if not key.startswith('x_'):
                    continue
                _, function, dimension = key.split('_')
                num, dim = int(function), int(dimension)
                with self.subTest(function=num, dimension=dim):
                    population = baseline[key]
                    before = population.copy()
                    expected = baseline[f'y_{num}_{dim}']
                    problem = CEC2022(num, dim)
                    np.testing.assert_allclose(problem(population), expected, rtol=1e-10, atol=1e-7)
                    np.testing.assert_allclose(
                        np.array([problem(row) for row in population]),
                        expected, rtol=1e-10, atol=1e-7,
                    )
                    np.testing.assert_allclose(
                        cec2022_func(num).values(population.T).ObjFunc,
                        expected, rtol=1e-10, atol=1e-7,
                    )
                    np.testing.assert_allclose(
                        reference.cec22_test_func(population.ravel(), dim, len(population), num),
                        expected, rtol=1e-10, atol=1e-7,
                    )
                    np.testing.assert_array_equal(population, before)

    def test_public_batch_evaluation_uses_one_population_call(self):
        population = np.zeros((100, 20))
        for num in range(1, 13):
            problem = CEC2022(num, 20)
            with patch.object(problem, '_evaluate_population', wraps=problem._evaluate_population) as call:
                self.assertEqual(problem(population).shape, (100,))
                call.assert_called_once()
                self.assertEqual(call.call_args.args[0].shape, (100, 20))

    def test_invalid_inputs(self):
        for num, dim in ((0, 10), (13, 10), (1, 3), (6, 2), (7, 2), (8, 2)):
            with self.assertRaises(ValueError):
                CEC2022(num, dim)
        problem = CEC2022(1, 10)
        for shape in ((9,), (2, 9), (1, 2, 10)):
            with self.assertRaises(ValueError):
                problem(np.zeros(shape))

    def test_de_optimization(self):
        from autode.core import BatchUpdateMethod, Params, PubSub, create_optimizer
        from autode.core.stop_condition import StopCondition
        import autode.operators as ops

        events = PubSub()
        params = Params(events)
        search = create_optimizer(
            init_strategy=ops.population.init.random_batch(12),
            update_strategy=[BatchUpdateMethod(
                mutation=ops.mutation.rand_y(params.static(0.5), diff_size=1),
                crossover=ops.crossover.binomial(params.static(0.7)),
                reparation=ops.reparation.clip(),
                selection=ops.selection.elitist(),
            )],
            stop_condition=StopCondition(max_evals=120),
            params=params,
            events=events,
            seed=2022,
        )
        problem = CEC2022_PROBLEMS["F1"](ndims=10)
        position, fitness = search(problem.problem, -100, 100, 10)
        self.assertTrue(np.isfinite(fitness))
        np.testing.assert_allclose(problem.problem(position), fitness, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
