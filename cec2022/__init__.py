from functools import partial

import ioh
import numpy as np

from autode.core.stop_condition import StopCondition
from autode.lpsge.auto_de import ProblemInstance

# Keep the standalone NumPy reference evaluator available to existing callers.
from .cec2022 import CEC2022


class _IOHEvaluator:
    def __init__(self, num: int, ndims: int):
        if ndims not in (2, 10, 20):
            raise ValueError("CEC 2022 supports D=2, D=10 and D=20")
        if ndims == 2 and num in (6, 7, 8):
            raise ValueError("CEC 2022 hybrid functions F6-F8 are not defined for D=2")

        self.num = num
        self.ndims = ndims
        self.problem = ioh.get_problem(1000 + num, 1, ndims, ioh.ProblemClass.CEC2022)

    def __reduce__(self):
        # Joblib workers must construct their own native IOH problem.
        return type(self), (self.num, self.ndims)

    def __call__(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim not in (1, 2) or x.shape[-1] != self.ndims:
            raise ValueError(f"Expected a candidate or population with dimension {self.ndims}")
        if x.ndim == 1:
            return float(self.problem(x))
        if len(x) == 0:
            return np.empty(0)
        return np.asarray(self.problem(x))


def _cec_instance(num: int, ndims: int, name: str) -> ProblemInstance:
    evaluate = _IOHEvaluator(num, ndims)
    bias = evaluate.problem.optimum.y
    return ProblemInstance(
        problem=evaluate,
        ndims=ndims,
        name=name,
        stop_condition=StopCondition(
            max_evals=ndims * 10000,
            callback=lambda ctx: ctx.best()[1] <= bias,
        ),
        lb=-100,
        ub=100,
        global_optimum=bias,
    )


CEC2022_PROBLEMS = {
    f"F{num}": partial(_cec_instance, num=num, name=f"F{num}")
    for num in range(1, 13)
}
