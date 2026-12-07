from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from autode.operators.crossover import multiple_exponential


class MultipleExponentialTests(unittest.TestCase):
    def context(self, rng):
        return SimpleNamespace(random=rng,
                               individual=SimpleNamespace(pos=np.zeros(20)))

    def test_invalid_parameters(self):
        for t in (0, -1, np.nan, np.inf, -np.inf):
            with self.subTest(t=t), self.assertRaises(ValueError):
                multiple_exponential(lambda: 0.5, t=t)
        for cr in (np.nan, np.inf, -np.inf, -0.1, 1.1):
            with self.subTest(cr=cr), self.assertRaises(ValueError):
                multiple_exponential(lambda: cr)(
                    self.context(np.random.default_rng(42)), np.ones(20))

    def test_endpoints_and_normal_rates_terminate_without_mutating_inputs(self):
        for cr in (0.0, 0.1, 0.5, 0.9, 1.0):
            with self.subTest(cr=cr):
                ctx = self.context(np.random.default_rng(42))
                donor = np.ones(20)
                actual = multiple_exponential(lambda: cr)(ctx, donor)
                self.assertEqual(actual.shape, donor.shape)
                self.assertTrue(np.isin(actual, (0, 1)).all())
                np.testing.assert_array_equal(ctx.individual.pos, np.zeros(20))
                np.testing.assert_array_equal(donor, np.ones(20))
                if cr == 0:
                    np.testing.assert_array_equal(actual, np.zeros(20))
                elif cr == 1:
                    np.testing.assert_array_equal(actual, donor)

    def test_no_progress_raises_instead_of_hanging(self):
        rng = Mock()
        rng.integers.return_value = 0
        rng.random.return_value = 1.0
        with self.assertRaisesRegex(RuntimeError, 'made no progress'):
            multiple_exponential(lambda: 0.5)(self.context(rng), np.ones(20))
        self.assertEqual(rng.random.call_count, 10_000)

    def test_empty_input(self):
        ctx = SimpleNamespace(individual=SimpleNamespace(pos=np.array([])))
        self.assertEqual(multiple_exponential(lambda: 0.5)(ctx, []).size, 0)
