import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from autode.core import BatchUpdateMethod, Individual
from autode.core.params import AdaptativeParam, ParamPerformance, ParamValueLearned
from autode.operators.params.ilshade import IlShade
from autode.operators.params.jso import Jso
from autode.operators.selection import elitist


class ShadeVariantTests(unittest.TestCase):
    def test_memory_blends_with_destination_and_rotates_through_fixed_slot(self):
        memory = IlShade.memory(3)
        param = AdaptativeParam(IlShade.normal(initial_value=.8)(0))
        ctx = Mock()
        ctx.population.has_improvements.return_value = True
        param.start_collection(ctx)
        for index, cr in enumerate((.2, .8)):
            ind = SimpleNamespace(id=index, improved=True, improvement=1.)
            param.get_collected_values()[index] = ParamPerformance(cr, ind)
        param.set_value(ParamValueLearned(.9))
        for _ in range(3):
            memory.end_memorization(ctx, [param])
        self.assertAlmostEqual(memory._entries[0].get(0).value, .74)
        self.assertEqual(memory._entries[2].get(0).value, .9)
        memory.end_memorization(ctx, [param])
        self.assertAlmostEqual(memory._entries[0].get(0).value, .71)

    def test_parameter_phases(self):
        ctx = Mock()
        ctx.parent.max_gen.return_value = sys.maxsize
        ctx.parent.max_evals.return_value = 100
        for used, il_limits, jso_limits in [
            (24, (.7, .5), (.7, .7)),
            (25, (.8, .25), (.7, .6)),
            (50, (.9, 0), (.7, 0)),
            (60, (.9, 0), (1, 0)),
            (75, (1, 0), (1, 0)),
        ]:
            ctx.parent.num_evals.return_value = used
            for rules, limits in ((IlShade, il_limits), (Jso, jso_limits)):
                self.assertEqual((rules.cauchy_repair_strategy()(ctx, 1),
                                  rules.normal_repair_strategy()(ctx, 0)), limits)
        ctx.parent.max_gen.return_value = 20
        ctx.parent.num_gen.return_value = 1
        self.assertEqual(Jso.normal_repair_strategy()(ctx, 0), .7)

    def test_fitness_tie_replaces_parent_without_recording_success(self):
        method = BatchUpdateMethod(mutation=Mock(), selection=elitist(), accept_fitness_ties=True)
        parent = Individual(pos=np.array([0.]), fit=1., index=0, id=0)
        result = method.evaluate(None, parent, np.array([2.]), 1.)
        np.testing.assert_array_equal(result.survivor.pos, [2.])
        self.assertFalse(result.survivor.improved)
        self.assertIsNone(result.archived)
        win = method.evaluate(None, parent, np.array([3.]), .5)
        self.assertTrue(win.survivor.improved)
        np.testing.assert_array_equal(win.archived.pos, parent.pos)
