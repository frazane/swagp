import typing as tp

import jax
import jax.numpy as jnp
from flax import nnx
from jaxtyping import Array, Float

from swagp.gp.kernels.base import (
    AbstractStationaryKernel,
    KernelBase,
    _check_active_dims,
    _squared_distance,
)
from swagp.gp.kernels.rff import RFF
from swagp.gp.params import NonNegative, _init_check_params

JITTER = 1e-6


class RBF(KernelBase, AbstractStationaryKernel):
    """Radial Basis Function kernel."""

    def __init__(
        self,
        active_dims: list[int] | int,
        *,
        variance: Float[Array, ""] | None = None,
        lengthscale: Float[Array, ""] | None = None,
    ):
        self.n_dims, self.active_dims = _check_active_dims(active_dims)

        self.variance = _init_check_params(variance if variance else 1.0, NonNegative)
        self.lengthscale = _init_check_params(
            lengthscale if lengthscale else [1.0] * self.n_dims, NonNegative
        )

    def __call__(
        self, x1: Float[Array, "D"], x2: Float[Array, "D"]
    ) -> Float[Array, ""]:
        x1, x2 = x1[(self.active_dims,)], x2[(self.active_dims,)]
        x1 /= self.lengthscale
        x2 /= self.lengthscale
        return self.variance * jnp.exp(-0.5 * _squared_distance(x1, x2))

    def as_rff(self, n_basis_fns: int, *, key: jax.Array):
        return RFF(
            n_basis_fns,
            self.active_dims if isinstance(self.active_dims, list) else self.n_dims,
            key=key,
            variance=self.variance,
            lengthscale=self.lengthscale,
        )


def _asarray(x):
    return jnp.asarray(x, dtype="float32")


__all__ = ["RBF"]
