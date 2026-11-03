from functools import partial

from autode.core.stop_condition import StopCondition
from autode.lpsge.auto_de import ProblemInstance

from .cec2022 import CEC2022


def _cec_instance(num: int, ndims: int, name: str)->ProblemInstance:
    problem = CEC2022(func_num=num, ndim=ndims)
    bias = CEC2022.BIASES[num]

    def evaluate(x):
        return problem(x)

    return ProblemInstance(
        problem=evaluate,
        ndims=ndims, 
        name=name,
        stop_condition=StopCondition(
            max_evals=ndims*10000, 
            callback=lambda ctx: (ctx.best()[1] - bias) <= 0
        ),
        lb=-100, 
        ub=100,
        global_optimum=bias
    )


CEC2022_PROBLEMS = {
    "F1": partial(_cec_instance, num=1, name="F1"),
    "F2": partial(_cec_instance, num=2, name="F2"),
    "F3": partial(_cec_instance, num=3, name="F3"),
    "F4": partial(_cec_instance, num=4, name="F4"),
    "F5": partial(_cec_instance, num=5, name="F5"),
    "F6": partial(_cec_instance, num=6, name="F6"),
    "F7": partial(_cec_instance, num=7, name="F7"),
    "F8": partial(_cec_instance, num=8, name="F8"),
    "F9": partial(_cec_instance, num=9, name="F9"),
    "F10": partial(_cec_instance, num=10, name="F10"),
    "F11": partial(_cec_instance, num=11, name="F11"),
    "F12": partial(_cec_instance, num=12, name="F12")
}
