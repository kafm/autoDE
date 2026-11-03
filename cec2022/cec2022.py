"""Vectorized NumPy implementation of Abhishek Kumar's original CEC2022 code.

Original code:
@author: Abhishek Kumar
@email: abhishek.kumar.eee13@iitbhu.ac.in
Source: https://github.com/P-N-Suganthan/2022-SO-BO/blob/main/Python-CEC2022.zip

Population evaluation preserves the original reference's function behavior,
including its Schaffer F7 and Step Rastrigin conventions. Vectorized reductions
can differ in floating-point rounding from the scalar implementation.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np


@lru_cache(maxsize=None)
def _load_reference_file(path):
    """Load immutable benchmark data once per file."""
    data = np.loadtxt(path)
    data.setflags(write=False)
    return data


PI = np.pi


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def _as_2d(x: np.ndarray) -> tuple[np.ndarray, bool]:
    """Return x as (N, D) and whether the original input was 1-D."""
    if x.ndim == 1:
        return x[None, :], True
    if x.ndim != 2:
        raise ValueError("x must have shape (D,) or (N, D)")
    return x, False


def _restore_shape(y: np.ndarray, squeeze: bool) -> np.ndarray:
    """Return scalar-like value for 1-D input, otherwise (N,)."""
    return y[0] if squeeze else y


def sr_func(
    x: np.ndarray,
    shift: Optional[np.ndarray] = None,
    rotation: Optional[np.ndarray] = None,
    sh_rate: float = 1.0,
    s_flag: bool = True,
    r_flag: bool = True,
) -> np.ndarray:
    """
    Shift, scale and rotate a population.

    Parameters
    ----------
    x
        Shape (N, D).
    shift
        Shape (D,).
    rotation
        Shape (D, D).
    """
    z = x

    if s_flag:
        if shift is None:
            raise ValueError("shift is required when s_flag=True")
        z = z - shift

    z = z * sh_rate

    if r_flag:
        if rotation is None:
            raise ValueError("rotation is required when r_flag=True")
        z = z @ rotation.T

    return z


# ---------------------------------------------------------------------
# Basic benchmark functions
# Each accepts (N, D) and returns (N,)
# ---------------------------------------------------------------------

def ellips_func(
    x: np.ndarray,
    shift: Optional[np.ndarray] = None,
    rotation: Optional[np.ndarray] = None,
    s_flag: bool = True,
    r_flag: bool = True,
) -> np.ndarray:
    z = sr_func(x, shift, rotation, 1.0, s_flag, r_flag)
    d = z.shape[1]
    idx = np.arange(d, dtype=z.dtype)
    weights = np.power(10.0, 6.0 * idx / (d - 1))
    return np.sum(weights * z * z, axis=1)


def bent_cigar_func(
    x: np.ndarray,
    shift: Optional[np.ndarray] = None,
    rotation: Optional[np.ndarray] = None,
    s_flag: bool = True,
    r_flag: bool = True,
) -> np.ndarray:
    z = sr_func(x, shift, rotation, 1.0, s_flag, r_flag)
    return z[:, 0] ** 2 + 1.0e6 * np.sum(z[:, 1:] ** 2, axis=1)


def discus_func(
    x: np.ndarray,
    shift: Optional[np.ndarray] = None,
    rotation: Optional[np.ndarray] = None,
    s_flag: bool = True,
    r_flag: bool = True,
) -> np.ndarray:
    z = sr_func(x, shift, rotation, 1.0, s_flag, r_flag)
    return 1.0e6 * z[:, 0] ** 2 + np.sum(z[:, 1:] ** 2, axis=1)


def rosenbrock_func(
    x: np.ndarray,
    shift: Optional[np.ndarray] = None,
    rotation: Optional[np.ndarray] = None,
    s_flag: bool = True,
    r_flag: bool = True,
) -> np.ndarray:
    z = sr_func(x, shift, rotation, 2.048 / 100.0, s_flag, r_flag) + 1.0
    return np.sum(
        100.0 * (z[:, :-1] ** 2 - z[:, 1:]) ** 2
        + (z[:, :-1] - 1.0) ** 2,
        axis=1,
    )


def ackley_func(
    x: np.ndarray,
    shift: Optional[np.ndarray] = None,
    rotation: Optional[np.ndarray] = None,
    s_flag: bool = True,
    r_flag: bool = True,
) -> np.ndarray:
    z = sr_func(x, shift, rotation, 1.0, s_flag, r_flag)
    d = z.shape[1]
    sum1 = np.sum(z * z, axis=1)
    sum2 = np.sum(np.cos(2.0 * PI * z), axis=1)
    return (
        np.e
        - 20.0 * np.exp(-0.2 * np.sqrt(sum1 / d))
        - np.exp(sum2 / d)
        + 20.0
    )


def griewank_func(
    x: np.ndarray,
    shift: Optional[np.ndarray] = None,
    rotation: Optional[np.ndarray] = None,
    s_flag: bool = True,
    r_flag: bool = True,
) -> np.ndarray:
    z = sr_func(x, shift, rotation, 600.0 / 100.0, s_flag, r_flag)
    idx = np.arange(1, z.shape[1] + 1, dtype=z.dtype)
    return (
        1.0
        + np.sum(z * z, axis=1) / 4000.0
        - np.prod(np.cos(z / np.sqrt(idx)), axis=1)
    )


def rastrigin_func(
    x: np.ndarray,
    shift: Optional[np.ndarray] = None,
    rotation: Optional[np.ndarray] = None,
    s_flag: bool = True,
    r_flag: bool = True,
) -> np.ndarray:
    z = sr_func(x, shift, rotation, 5.12 / 100.0, s_flag, r_flag)
    return np.sum(z * z - 10.0 * np.cos(2.0 * PI * z) + 10.0, axis=1)


def schwefel_func(
    x: np.ndarray,
    shift: Optional[np.ndarray] = None,
    rotation: Optional[np.ndarray] = None,
    s_flag: bool = True,
    r_flag: bool = True,
) -> np.ndarray:
    z = sr_func(x, shift, rotation, 1000.0 / 100.0, s_flag, r_flag)
    z = z + 420.9687462275036
    d = z.shape[1]

    mod_pos = np.remainder(z, 500.0)
    t_pos = 500.0 - mod_pos
    val_pos = -t_pos * np.sin(np.sqrt(t_pos)) + ((z - 500.0) / 100.0) ** 2 / d

    az = np.abs(z)
    mod_neg = np.remainder(az, 500.0)
    t_neg = 500.0 - mod_neg
    val_neg = -(-500.0 + mod_neg) * np.sin(np.sqrt(t_neg)) + ((z + 500.0) / 100.0) ** 2 / d

    val_mid = -z * np.sin(np.sqrt(np.abs(z)))

    contrib = np.where(
        z > 500.0,
        val_pos,
        np.where(z < -500.0, val_neg, val_mid),
    )

    return np.sum(contrib, axis=1) + 418.9828872724338 * d


def grie_rosen_func(
    x: np.ndarray,
    shift: Optional[np.ndarray] = None,
    rotation: Optional[np.ndarray] = None,
    s_flag: bool = True,
    r_flag: bool = True,
) -> np.ndarray:
    z = sr_func(x, shift, rotation, 5.0 / 100.0, s_flag, r_flag) + 1.0
    z_next = np.roll(z, -1, axis=1)
    temp = 100.0 * (z * z - z_next) ** 2 + (z - 1.0) ** 2
    return np.sum(temp * temp / 4000.0 - np.cos(temp) + 1.0, axis=1)


def escaffer6_func(
    x: np.ndarray,
    shift: Optional[np.ndarray] = None,
    rotation: Optional[np.ndarray] = None,
    s_flag: bool = True,
    r_flag: bool = True,
) -> np.ndarray:
    z = sr_func(x, shift, rotation, 1.0, s_flag, r_flag)
    z_next = np.roll(z, -1, axis=1)
    r2 = z * z + z_next * z_next
    numerator = np.sin(np.sqrt(r2)) ** 2 - 0.5
    denominator = (1.0 + 0.001 * r2) ** 2
    return np.sum(0.5 + numerator / denominator, axis=1)


def happycat_func(
    x: np.ndarray,
    shift: Optional[np.ndarray] = None,
    rotation: Optional[np.ndarray] = None,
    s_flag: bool = True,
    r_flag: bool = True,
) -> np.ndarray:
    z = sr_func(x, shift, rotation, 5.0 / 100.0, s_flag, r_flag) - 1.0
    d = z.shape[1]
    r2 = np.sum(z * z, axis=1)
    sum_z = np.sum(z, axis=1)
    return np.power(np.abs(r2 - d), 0.25) + (0.5 * r2 + sum_z) / d + 0.5


def hgbat_func(
    x: np.ndarray,
    shift: Optional[np.ndarray] = None,
    rotation: Optional[np.ndarray] = None,
    s_flag: bool = True,
    r_flag: bool = True,
) -> np.ndarray:
    z = sr_func(x, shift, rotation, 5.0 / 100.0, s_flag, r_flag) - 1.0
    d = z.shape[1]
    r2 = np.sum(z * z, axis=1)
    sum_z = np.sum(z, axis=1)
    return (
        np.sqrt(np.abs(r2 * r2 - sum_z * sum_z))
        + (0.5 * r2 + sum_z) / d
        + 0.5
    )


def schaffer_f7_func(
    x: np.ndarray,
    shift: Optional[np.ndarray] = None,
    rotation: Optional[np.ndarray] = None,
    s_flag: bool = True,
    r_flag: bool = True,
) -> np.ndarray:
    z = sr_func(x, shift, rotation, 1.0, s_flag, r_flag)
    s = np.sqrt(z[:, :-1] ** 2 + z[:, 1:] ** 2)
    term = np.sqrt(s) * (1.0 + np.sin(50.0 * np.power(s, 0.2)) ** 2)
    return (np.sum(term, axis=1) / (z.shape[1] - 1)) ** 2


def step_rastrigin_func(
    x: np.ndarray,
    shift: Optional[np.ndarray] = None,
    rotation: Optional[np.ndarray] = None,
    s_flag: bool = True,
    r_flag: bool = True,
) -> np.ndarray:
    return rastrigin_func(x, shift, rotation, s_flag, r_flag)


def levy_func(
    x: np.ndarray,
    shift: Optional[np.ndarray] = None,
    rotation: Optional[np.ndarray] = None,
    s_flag: bool = True,
    r_flag: bool = True,
) -> np.ndarray:
    z = sr_func(x, shift, rotation, 1.0, s_flag, r_flag)
    w = 1.0 + z / 4.0

    term1 = np.sin(PI * w[:, 0]) ** 2
    term3 = (
        (w[:, -1] - 1.0) ** 2
        * (1.0 + np.sin(2.0 * PI * w[:, -1]) ** 2)
    )

    wi = w[:, :-1]
    middle = np.sum(
        (wi - 1.0) ** 2
        * (1.0 + 10.0 * np.sin(PI * wi + 1.0) ** 2),
        axis=1,
    )

    return term1 + middle + term3


def zakharov_func(
    x: np.ndarray,
    shift: Optional[np.ndarray] = None,
    rotation: Optional[np.ndarray] = None,
    s_flag: bool = True,
    r_flag: bool = True,
) -> np.ndarray:
    z = sr_func(x, shift, rotation, 1.0, s_flag, r_flag)
    idx = np.arange(1, z.shape[1] + 1, dtype=z.dtype)
    sum1 = np.sum(z * z, axis=1)
    sum2 = np.sum(0.5 * idx * z, axis=1)
    return sum1 + sum2 ** 2 + sum2 ** 4


def katsuura_func(
    x: np.ndarray,
    shift: Optional[np.ndarray] = None,
    rotation: Optional[np.ndarray] = None,
    s_flag: bool = True,
    r_flag: bool = True,
) -> np.ndarray:
    z = sr_func(x, shift, rotation, 5.0 / 100.0, s_flag, r_flag)
    d = z.shape[1]

    j = np.arange(1, 33, dtype=z.dtype)
    p = np.power(2.0, j)

    expanded = z[:, :, None] * p[None, None, :]
    temp = np.sum(
        np.abs(expanded - np.floor(expanded + 0.5)) / p[None, None, :],
        axis=2,
    )

    i = np.arange(1, d + 1, dtype=z.dtype)
    exponent = 10.0 / (float(d) ** 1.2)

    product = np.prod(
        np.power(1.0 + i[None, :] * temp, exponent),
        axis=1,
    )

    scale = 10.0 / (d * d)
    return product * scale - scale


# ---------------------------------------------------------------------
# Hybrid functions
# ---------------------------------------------------------------------

def _group_sizes(d: int, proportions: tuple[float, ...]) -> list[int]:
    sizes: list[int] = []
    used = 0

    for p in proportions[:-1]:
        size = int(np.ceil(p * d))
        sizes.append(size)
        used += size

    sizes.append(d - used)
    return sizes


def _shuffle_population(x: np.ndarray, shuffle: np.ndarray) -> np.ndarray:
    # CEC shuffle files are one-based.
    return np.take(x, shuffle - 1, axis=1)


def hf02(
    x: np.ndarray,
    shift: np.ndarray,
    rotation: np.ndarray,
    shuffle: np.ndarray,
) -> np.ndarray:
    z = sr_func(x, shift, rotation)
    z = _shuffle_population(z, shuffle)

    sizes = _group_sizes(z.shape[1], (0.4, 0.4, 0.2))
    a, b = sizes[0], sizes[0] + sizes[1]

    return (
        bent_cigar_func(z[:, :a], s_flag=False, r_flag=False)
        + hgbat_func(z[:, a:b], s_flag=False, r_flag=False)
        + rastrigin_func(z[:, b:], s_flag=False, r_flag=False)
    )


def hf10(
    x: np.ndarray,
    shift: np.ndarray,
    rotation: np.ndarray,
    shuffle: np.ndarray,
) -> np.ndarray:
    z = sr_func(x, shift, rotation)
    z = _shuffle_population(z, shuffle)

    sizes = _group_sizes(z.shape[1], (0.1, 0.2, 0.2, 0.2, 0.1, 0.2))
    cuts = np.cumsum(sizes).tolist()

    groups = [
        z[:, 0:cuts[0]],
        z[:, cuts[0]:cuts[1]],
        z[:, cuts[1]:cuts[2]],
        z[:, cuts[2]:cuts[3]],
        z[:, cuts[3]:cuts[4]],
        z[:, cuts[4]:],
    ]

    return (
        hgbat_func(groups[0], s_flag=False, r_flag=False)
        + katsuura_func(groups[1], s_flag=False, r_flag=False)
        + ackley_func(groups[2], s_flag=False, r_flag=False)
        + rastrigin_func(groups[3], s_flag=False, r_flag=False)
        + schwefel_func(groups[4], s_flag=False, r_flag=False)
        + schaffer_f7_func(z[:, :sizes[5]], s_flag=False, r_flag=False)
    )


def hf06(
    x: np.ndarray,
    shift: np.ndarray,
    rotation: np.ndarray,
    shuffle: np.ndarray,
) -> np.ndarray:
    z = sr_func(x, shift, rotation)
    z = _shuffle_population(z, shuffle)

    sizes = _group_sizes(z.shape[1], (0.3, 0.2, 0.2, 0.1, 0.2))
    cuts = np.cumsum(sizes).tolist()

    groups = [
        z[:, 0:cuts[0]],
        z[:, cuts[0]:cuts[1]],
        z[:, cuts[1]:cuts[2]],
        z[:, cuts[2]:cuts[3]],
        z[:, cuts[3]:],
    ]

    return (
        katsuura_func(groups[0], s_flag=False, r_flag=False)
        + happycat_func(groups[1], s_flag=False, r_flag=False)
        + grie_rosen_func(groups[2], s_flag=False, r_flag=False)
        + schwefel_func(groups[3], s_flag=False, r_flag=False)
        + ackley_func(groups[4], s_flag=False, r_flag=False)
    )


# ---------------------------------------------------------------------
# Composition functions
# ---------------------------------------------------------------------

def cf_cal(
    x: np.ndarray,
    shifts: np.ndarray,
    delta: np.ndarray,
    bias: np.ndarray,
    fit: np.ndarray,
) -> np.ndarray:
    """
    Vectorized CEC composition weighting.

    x       : (N, D)
    shifts  : (C, D)
    delta   : (C,)
    bias    : (C,)
    fit     : (N, C)
    """
    fit = fit + bias[None, :]

    diff = x[:, None, :] - shifts[None, :, :]
    dist2 = np.sum(diff * diff, axis=2)  # (N, C)

    # Match the reference's finite optimum weights and uniform underflow fallback.
    inverse_distance = np.zeros_like(dist2)
    np.divide(1.0, dist2, out=inverse_distance, where=dist2 != 0.0)
    w = np.sqrt(inverse_distance) * np.exp(
        -dist2 / 2.0 / x.shape[1] / delta[None, :] ** 2
    )
    w = np.where(dist2 == 0.0, 1.0e99, w)
    w_sum = np.sum(w, axis=1, keepdims=True)
    weights = np.full_like(w, 1.0 / w.shape[1])
    np.divide(w, w_sum, out=weights, where=w_sum != 0.0)
    return np.sum(weights * fit, axis=1)


DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "input_data"

# ---------------------------------------------------------------------
# CEC 2022 suite
# ---------------------------------------------------------------------

class CEC2022:
    """Vectorized CPU NumPy evaluator, with the original reference semantics.

    Accepts (D,) or (N, D). All candidate arithmetic is batched; input files
    are cached. Preserve the reference's unrotated F3, discarded F4 step,
    and F7 Schaffer component's use of the leading shuffled coordinates.
    Floating-point reduction order may differ from the scalar reference.
    """

    BIASES = {
        1: 300.0,
        2: 400.0,
        3: 600.0,
        4: 800.0,
        5: 900.0,
        6: 1800.0,
        7: 2000.0,
        8: 2200.0,
        9: 2300.0,
        10: 2400.0,
        11: 2600.0,
        12: 2700.0,
    }

    def __init__(
        self,
        func_num: int,
        ndim: int,
        data_dir: str | Path | None = None,
        dtype=np.float64,
    ):
        if func_num not in range(1, 13):
            raise ValueError("func_num must be in [1, 12]")

        if ndim not in (2, 10, 20):
            raise ValueError("CEC 2022 supports D=2, D=10 and D=20")

        if ndim == 2 and func_num in (6, 7, 8):
            raise ValueError("CEC 2022 hybrid functions F6-F8 are not defined for D=2")

        self.func_num = func_num
        self.ndim = ndim

        self.data_dir = (
            Path(data_dir)
            if data_dir is not None
            else DEFAULT_DATA_DIR
        )
        self.dtype = dtype

        self.shift = self._load_shift()
        self.rotation = self._load_rotation()
        self.shuffle = self._load_shuffle()

    # -----------------------------------------------------------------
    # Loading
    # -----------------------------------------------------------------

    def _load_shift(self) -> np.ndarray:
        path = self.data_dir / f"shift_data_{self.func_num}.txt"
        data = np.asarray(_load_reference_file(path), dtype=self.dtype)

        if self.func_num < 9:
            data = data.reshape(-1)[: self.ndim]
        else:
            if data.ndim == 1:
                if data.size % self.ndim != 0:
                    raise ValueError(f"Invalid shift file shape: {path}")
                data = data.reshape(-1, self.ndim)
            else:
                data = data[:, : self.ndim]

            # The supplied reference allocates cf_num - 1 = 9 shift
            # vectors for composition functions.
            data = data[:9]

        return np.array(data, dtype=self.dtype)

    def _load_rotation(self) -> np.ndarray:
        path = self.data_dir / f"M_{self.func_num}_D{self.ndim}.txt"
        data = np.asarray(_load_reference_file(path), dtype=self.dtype)

        if self.func_num < 9:
            data = data.reshape(self.ndim, self.ndim)
        else:
            data = data.reshape(-1, self.ndim, self.ndim)

        return np.array(data, dtype=self.dtype)

    def _load_shuffle(self) -> Optional[np.ndarray]:
        if self.func_num not in (6, 7, 8):
            return None

        path = self.data_dir / f"shuffle_data_{self.func_num}_D{self.ndim}.txt"
        data = np.asarray(_load_reference_file(path), dtype=np.int32).reshape(-1)
        return np.array(data, dtype=np.int32)

    # -----------------------------------------------------------------
    # Composition functions
    # -----------------------------------------------------------------

    def _cf01(self, x: np.ndarray) -> np.ndarray:
        s = self.shift
        m = self.rotation

        fit = np.stack(
            [
                rosenbrock_func(x, s[0], m[0]),
                ellips_func(x, s[1], m[1]) * (1.0e4 / 1.0e10),
                bent_cigar_func(x, s[2], m[2]) * (1.0e4 / 1.0e30),
                discus_func(x, s[3], m[3]) * (1.0e4 / 1.0e10),
                ellips_func(x, s[4], m[4], r_flag=False) * (1.0e4 / 1.0e10),
            ],
            axis=1,
        )

        return cf_cal(
            x,
            s[:5],
            np.array([10, 20, 30, 40, 50], dtype=self.dtype),
            np.array([0, 200, 300, 100, 400], dtype=self.dtype),
            fit,
        )

    def _cf02(self, x: np.ndarray) -> np.ndarray:
        s = self.shift
        m = self.rotation

        fit = np.stack(
            [
                schwefel_func(x, s[0], m[0], r_flag=False),
                rastrigin_func(x, s[1], m[1]),
                hgbat_func(x, s[2], m[2]),
            ],
            axis=1,
        )

        return cf_cal(
            x,
            s[:3],
            np.array([20, 10, 10], dtype=self.dtype),
            np.array([0, 200, 100], dtype=self.dtype),
            fit,
        )

    def _cf06(self, x: np.ndarray) -> np.ndarray:
        s = self.shift
        m = self.rotation

        fit = np.stack(
            [
                escaffer6_func(x, s[0], m[0]) * (1.0e4 / 2.0e7),
                schwefel_func(x, s[1], m[1]),
                griewank_func(x, s[2], m[2]) * (1000.0 / 100.0),
                rosenbrock_func(x, s[3], m[3]),
                rastrigin_func(x, s[4], m[4]) * (1.0e4 / 1.0e3),
            ],
            axis=1,
        )

        return cf_cal(
            x,
            s[:5],
            np.array([20, 20, 30, 30, 20], dtype=self.dtype),
            np.array([0, 200, 300, 400, 200], dtype=self.dtype),
            fit,
        )

    def _cf07(self, x: np.ndarray) -> np.ndarray:
        s = self.shift
        m = self.rotation

        fit = np.stack(
            [
                hgbat_func(x, s[0], m[0]) * (1.0e4 / 1.0e3),
                rastrigin_func(x, s[1], m[1]) * (1.0e4 / 1.0e3),
                schwefel_func(x, s[2], m[2]) * (1.0e4 / 4.0e3),
                bent_cigar_func(x, s[3], m[3]) * (1.0e4 / 1.0e30),
                ellips_func(x, s[4], m[4]) * (1.0e4 / 1.0e10),
                escaffer6_func(x, s[5], m[5]) * (1.0e4 / 2.0e7),
            ],
            axis=1,
        )

        return cf_cal(
            x,
            s[:6],
            np.array([10, 20, 30, 40, 50, 60], dtype=self.dtype),
            np.array([0, 300, 500, 100, 400, 200], dtype=self.dtype),
            fit,
        )

    # -----------------------------------------------------------------
    # Evaluation
    # -----------------------------------------------------------------

    def _evaluate_population(self, x: np.ndarray) -> np.ndarray:
        f = self.func_num

        if f == 1:
            value = zakharov_func(x, self.shift, self.rotation)
        elif f == 2:
            value = rosenbrock_func(x, self.shift, self.rotation)
        elif f == 3:
            value = schaffer_f7_func(x, self.shift, self.rotation, r_flag=False)
        elif f == 4:
            value = step_rastrigin_func(x, self.shift, self.rotation)
        elif f == 5:
            value = levy_func(x, self.shift, self.rotation)
        elif f == 6:
            value = hf02(x, self.shift, self.rotation, self.shuffle)
        elif f == 7:
            value = hf10(x, self.shift, self.rotation, self.shuffle)
        elif f == 8:
            value = hf06(x, self.shift, self.rotation, self.shuffle)
        elif f == 9:
            value = self._cf01(x)
        elif f == 10:
            value = self._cf02(x)
        elif f == 11:
            value = self._cf06(x)
        else:
            value = self._cf07(x)

        return value + self.BIASES[f]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=self.dtype)

        x, squeeze = _as_2d(x)

        if x.shape[1] != self.ndim:
            raise ValueError(
                f"Expected candidate dimension {self.ndim}, got {x.shape[1]}"
            )

        y = self._evaluate_population(x)
        return _restore_shape(y, squeeze)


@lru_cache(maxsize=None)
def _get_evaluator(func_num, ndim):
    return CEC2022(func_num, ndim)


def cec22_test_func(x, nx, mx, func_num):
    """Evaluate mx candidates supplied as a flat or row-based array."""
    candidates = np.asarray(x, dtype=float).reshape(mx, nx)
    return _get_evaluator(func_num, nx)(candidates)


class cec2022_func:
    """Original (D, N) compatibility interface, exposing fitness in ObjFunc."""

    def __init__(self, func_num):
        self.func = func_num

    def values(self, x):
        candidates = np.asarray(x, dtype=float)
        if candidates.ndim != 2:
            raise ValueError("x must have shape (D, N)")
        nx = candidates.shape[0]
        if not hasattr(self, "_vectorized") or self._vectorized.ndim != nx:
            self._vectorized = CEC2022(self.func, nx)
        self.ObjFunc = self._vectorized(candidates.T)
        return self
