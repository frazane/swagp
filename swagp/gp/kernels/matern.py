import typing as tp

import jax
import jax.numpy as jnp
from flax import nnx
from jaxtyping import Array, Float

from swagp.gp.kernels.base import (
    AbstractStationaryKernel,
    KernelBase,
    _check_active_dims,
    _euclidean_distance,
)
from swagp.gp.kernels.rff import RFF
from swagp.gp.params import NonNegative, _init_check_params

JITTER = 1e-6


class Matern(KernelBase, AbstractStationaryKernel):
    """Matern kernel."""

    def __init__(
        self,
        active_dims: list[int] | int,
        *,
        variance: Float[Array, ""] | None = None,
        lengthscale: Float[Array, ""] | None = None,
        smoothness: tp.Literal[1, 3, 5] = 3,
    ):
        self.n_dims, self.active_dims = _check_active_dims(active_dims)
        self.variance = _init_check_params(variance if variance else 1.0, NonNegative)
        self.lengthscale = _init_check_params(
            lengthscale if lengthscale else [1.0] * self.n_dims, NonNegative
        )
        self.smoothness = smoothness

        if smoothness == 1:
            self._simplified =  _smoothness_1
        elif smoothness == 3:
            self._simplified =  _smoothness_3
        elif smoothness == 5:
            self._simplified =  _smoothness_5

    def __call__(
        self, x1: Float[Array, "D"], x2: Float[Array, "D"]
    ) -> Float[Array, ""]:
        x1, x2 = x1[(self.active_dims,)], x2[(self.active_dims,)]
        x1 /= self.lengthscale
        x2 /= self.lengthscale
        tau = _euclidean_distance(x1, x2)
        K = self._simplified(self.variance, tau)
        return K.squeeze()

    def as_rff(self, n_basis_fns: int, *, key: jax.Array):
        return RFF(
            n_basis_fns,
            self.active_dims if isinstance(self.active_dims, list) else self.n_dims,
            key=key,
            variance=self.variance,
            lengthscale=self.lengthscale,
            spectral_density="t",
            sd_args=(self.smoothness,),
        )

def _smoothness_1(variance, tau):
    return variance * jnp.exp(-tau)

def _smoothness_3(variance, tau):
    return variance * (1.0 + jnp.sqrt(3.0) * tau)* jnp.exp(-jnp.sqrt(3.0) * tau)

def _smoothness_5(variance, tau):
    return (
        variance
        * (1.0 + jnp.sqrt(5.0) * tau + 5.0 / 3.0 * jnp.square(tau))
        * jnp.exp(-jnp.sqrt(5.0) * tau)
    )