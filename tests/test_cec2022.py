import unittest

import ioh
import numpy as np

from cec2022 import CEC2022_PROBLEMS


class CEC2022Tests(unittest.TestCase):
    def test_ioh_scalar_and_batch_evaluation(self):
        self.assertEqual(set(CEC2022_PROBLEMS), {f"F{i}" for i in range(1, 13)})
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

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            CEC2022_PROBLEMS["F1"](ndims=3)
        problem = CEC2022_PROBLEMS["F1"](ndims=10).problem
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
