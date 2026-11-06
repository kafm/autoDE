from typing import List, Optional, cast, Any, Dict, Tuple

from numpy.random import Generator
from autode.core import (
    MutationCallback,
    PubSub,
    GENERATION_START_EVT,
    GenerationContext,
)
from autode.core.events import GENERATION_FINALIZED_EVT
import numpy as np
import math


def cma(events: PubSub, initial_sigma: int = 0.5) -> MutationCallback:
    return CmaWrapper(events, initial_sigma).ask

class CmaWrapper:
    def __init__(self, events: PubSub, initial_sigma: float):
        self._unsub_gen_start = events.subscribe(GENERATION_START_EVT, self._start)
        self._unsub_gen_end = events.subscribe(GENERATION_FINALIZED_EVT, self._tell)
        self._initial_sigma = initial_sigma
        self._optimizer: Cma = None

    def __del__(self):
        self._unsub_gen_start()
        self._unsub_gen_end()

    def ask(self, _) -> List[float]:
        return self._optimizer.ask()

    def _tell(self, ctx: GenerationContext):
        self._optimizer.resize_population(ctx.population.size())
        self._optimizer.tell(ctx)

    def _start(self, ctx: GenerationContext):
        if self._optimizer is None:
            self._optimizer = Cma(
                population_size= ctx.popsize,
                mean=ctx.random.random(ctx.parent.ndims()),
                sigma=self._initial_sigma,
                rng=ctx.random
            )

"""
Bellow Code is from https://github.com/CyberAgentAILab/cmaes.
"""


_EPS = 1e-8
_MEAN_MAX = 1e32
_SIGMA_MAX = 1e32

class Cma:
    def __init__(
        self,
        mean: np.ndarray,
        sigma: float,
        rng: Generator,
        population_size: Optional[int] = None,
        cov: Optional[np.ndarray] = None,
    ):
        assert sigma > 0, "sigma must be non-zero positive value"

        assert np.all(
            np.abs(mean) < _MEAN_MAX
        ), f"Abs of all elements of mean vector must be less than {_MEAN_MAX}"

        n_dim = len(mean)
        assert n_dim > 1, "The dimension of mean must be larger than 1"

        if population_size is None:
            population_size = 4 + math.floor(3 * math.log(n_dim))  # (eq. 48)
        assert population_size > 0, "popsize must be non-zero positive value."

        raw_weights, mu_eff = self._rank_weights(population_size)

        # learning rate for the rank-one update
        alpha_cov = 2
        c1 = alpha_cov / ((n_dim + 1.3) ** 2 + mu_eff)
        # learning rate for the rank-μ update
        cmu = min(
            1 - c1 - 1e-8,  # 1e-8 is for large popsize.
            alpha_cov
            * (mu_eff - 2 + 1 / mu_eff)
            / ((n_dim + 2) ** 2 + alpha_cov * mu_eff / 2),
        )
        assert c1 <= 1 - cmu, "invalid learning rate for the rank-one update"
        assert cmu <= 1 - c1, "invalid learning rate for the rank-μ update"

        cm = 1  # (eq. 54)

        # learning rate for the cumulation for the step-size control (eq.55)
        c_sigma = (mu_eff + 2) / (n_dim + mu_eff + 5)
        d_sigma = 1 + 2 * max(0, math.sqrt((mu_eff - 1) / (n_dim + 1)) - 1) + c_sigma
        assert (
            c_sigma < 1
        ), "invalid learning rate for cumulation for the step-size control"

        # learning rate for cumulation for the rank-one update (eq.56)
        cc = (4 + mu_eff / n_dim) / (n_dim + 4 + 2 * mu_eff / n_dim)
        assert cc <= 1, "invalid learning rate for cumulation for the rank-one update"

        self._n_dim = n_dim

        self._cc = cc
        self._c1 = c1
        self._cmu = cmu
        self._c_sigma = c_sigma
        self._d_sigma = d_sigma
        self._cm = cm

        # E||N(0, I)|| (p.28)
        self._chi_n = math.sqrt(self._n_dim) * (
            1.0 - (1.0 / (4.0 * self._n_dim)) + 1.0 / (21.0 * (self._n_dim**2))
        )

        self._set_recombination(raw_weights, mu_eff)

        # evolution path
        self._p_sigma = np.zeros(n_dim)
        self._pc = np.zeros(n_dim)

        self._mean = mean.copy()

        if cov is None:
            self._C = np.eye(n_dim)
        else:
            assert cov.shape == (n_dim, n_dim), "Invalid shape of covariance matrix"
            self._C = cov

        self._sigma = sigma
        self._D: Optional[np.ndarray] = None
        self._B: Optional[np.ndarray] = None
        self._rng = rng


    @staticmethod
    def _rank_weights(size):
        if size < 2:
            raise ValueError("CMA recombination requires at least two individuals")
        raw = np.array([math.log((size + 1) / 2) - math.log(rank)
                        for rank in range(1, size + 1)])
        parents = raw[:size // 2]
        return raw, np.sum(parents) ** 2 / np.sum(parents ** 2)

    def _set_recombination(self, raw, mu_eff):
        weights = np.zeros_like(raw)
        positive = raw > 0
        weights[positive] = raw[positive] / np.sum(raw[positive])
        if self._cmu > 0:
            negative = raw[raw < 0]
            mu_eff_minus = np.sum(negative) ** 2 / np.sum(negative ** 2)
            alpha = min(
                1 + self._c1 / self._cmu,
                1 + 2 * mu_eff_minus / (mu_eff + 2),
                (1 - self._c1 - self._cmu) / (self._n_dim * self._cmu),
            )
            weights[raw < 0] = alpha * negative / np.sum(np.abs(negative))

        self._popsize = len(raw)
        self._mu = self._popsize // 2
        self._mu_eff = mu_eff
        self._weights = weights

    def resize_population(self, size: int):
        """Adjust recombination for the survivors, retaining the learned CMA state."""
        if size != self._popsize:
            self._set_recombination(*self._rank_weights(size))

    def __getstate__(self) -> Dict[str, Any]:
        attrs = {}
        for name in self.__dict__:
            if name == "_C":
                sym1d = _compress_symmetric(self._C)
                attrs["_c_1d"] = sym1d
                continue
            attrs[name] = getattr(self, name)
        return attrs

    def __setstate__(self, state: Dict[str, Any]) -> None:
        state["_C"] = _decompress_symmetric(state["_c_1d"])
        del state["_c_1d"]
        self.__dict__.update(state)

    def ask(self) -> np.ndarray:
        B, D = self._eigen_decomposition()
        z = self._rng.standard_normal(self._n_dim)  # ~ N(0, I)
        y = cast(np.ndarray, B.dot(np.diag(D))).dot(z)  # ~ N(0, C)
        x = self._mean + self._sigma * y  # ~ N(m, σ^2 C)
        return x

    def tell(self, ctx: GenerationContext):        
        """Tell evaluation values"""
        g = ctx.parent.num_gen()
        solutions = [(individual.pos, individual.fit) for individual in ctx.population.get_ranked()]
        assert len(solutions) == self._popsize, "Must tell popsize-length solutions."
        for s in solutions:
            assert np.all(
                np.abs(s[0]) < _MEAN_MAX
            ), f"Abs of all param values must be less than {_MEAN_MAX} to avoid overflow errors"

        # Sample new population of search_points, for k=1, ..., popsize
        B, D = self._eigen_decomposition()
        self._B, self._D = None, None

        x_k = np.array([s[0] for s in solutions])  # ~ N(m, σ^2 C)
        y_k = (x_k - self._mean) / self._sigma  # ~ N(0, C)

        # Selection and recombination
        y_w = np.sum(y_k[: self._mu].T * self._weights[: self._mu], axis=1)  # eq.41
        self._mean += self._cm * self._sigma * y_w

        # Step-size control
        C_2 = cast(
            np.ndarray, cast(np.ndarray, B.dot(np.diag(1 / D))).dot(B.T)
        )  # C^(-1/2) = B D^(-1) B^T
        self._p_sigma = (1 - self._c_sigma) * self._p_sigma + math.sqrt(
            self._c_sigma * (2 - self._c_sigma) * self._mu_eff
        ) * C_2.dot(y_w)

        norm_p_sigma = np.linalg.norm(self._p_sigma)
        log_scale = (self._c_sigma / self._d_sigma) * (norm_p_sigma / self._chi_n - 1)
        log_sigma = math.log(self._sigma) + log_scale
        if log_sigma >= math.log(_SIGMA_MAX):
            self._sigma = _SIGMA_MAX
        elif log_sigma <= math.log(_EPS):
            self._sigma = _EPS
        else:
            self._sigma = math.exp(log_sigma)

        # Covariance matrix adaption
        h_sigma_cond_left = norm_p_sigma / math.sqrt(
            1 - (1 - self._c_sigma) ** (2 * (g + 1))
        )
        h_sigma_cond_right = (1.4 + 2 / (self._n_dim + 1)) * self._chi_n
        h_sigma = 1.0 if h_sigma_cond_left < h_sigma_cond_right else 0.0  # (p.28)

        # (eq.45)
        self._pc = (1 - self._cc) * self._pc + h_sigma * math.sqrt(
            self._cc * (2 - self._cc) * self._mu_eff
        ) * y_w

        # (eq.46)
        w_io = self._weights * np.where(
            self._weights >= 0,
            1,
            self._n_dim / (np.linalg.norm(C_2.dot(y_k.T), axis=0) ** 2 + _EPS),
        )

        delta_h_sigma = (1 - h_sigma) * self._cc * (2 - self._cc)  # (p.28)
        assert delta_h_sigma <= 1

        # (eq.47)
        rank_one = np.outer(self._pc, self._pc)
        rank_mu = np.sum(
            np.array([w * np.outer(y, y) for w, y in zip(w_io, y_k)]), axis=0
        )
        self._C = (
            (
                1
                + self._c1 * delta_h_sigma
                - self._c1
                - self._cmu * np.sum(self._weights)
            )
            * self._C
            + self._c1 * rank_one
            + self._cmu * rank_mu
        )
            
    def _eigen_decomposition(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._B is not None and self._D is not None:
            return self._B, self._D

        self._C = (self._C + self._C.T) / 2
        D2, B = np.linalg.eigh(self._C)
        # Keep the inverse square root finite for singular covariance matrices.
        D = np.sqrt(np.maximum(D2, _EPS))
        self._C = np.dot(np.dot(B, np.diag(D**2)), B.T)

        self._B, self._D = B, D
        return B, D
    

def _compress_symmetric(sym2d: np.ndarray) -> np.ndarray:
    assert len(sym2d.shape) == 2 and sym2d.shape[0] == sym2d.shape[1]
    n = sym2d.shape[0]
    dim = (n * (n + 1)) // 2
    sym1d = np.zeros(dim)
    start = 0
    for i in range(n):
        sym1d[start : start + n - i] = sym2d[i][i:]  # noqa: E203
        start += n - i
    return sym1d


def _decompress_symmetric(sym1d: np.ndarray) -> np.ndarray:
    n = int(np.sqrt(sym1d.size * 2))
    assert (n * (n + 1)) // 2 == sym1d.size
    R, C = np.triu_indices(n)
    out = np.zeros((n, n), dtype=sym1d.dtype)
    out[R, C] = sym1d
    out[C, R] = sym1d
    return out
