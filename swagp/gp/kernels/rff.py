import typing as tp

import jax
import jax.numpy as jnp
import jax.random as jr
from flax import nnx
from jaxtyping import Array, Float

from swagp.gp.kernels.base import BasisKernelBase, _check_active_dims
from swagp.gp.params import NonNegative, Static


class RFF(BasisKernelBase):
    """Random Fourier Features kernel.
    
    This kernel approximates the RBF kernel when `spectral_density="normal"`
    and the Matern kernel when `spectral_density="t"` (in this case the smoothness
    parameter must also be passed to `sd_args`).
    """
    def __init__(
        self,
        n_basis_fns: int,
        active_dims: list[int] | int,
        *,
        key: jax.Array,
        variance: Float[Array, ""] | None = None,
        lengthscale: Float[Array, "D"] | None = None,
        spectral_density: tp.Literal["normal", "t"] = "normal",
        sd_args: tuple[tp.Any] = (),
    ):
        self.n_basis_fns = n_basis_fns
        self.n_dims, self.active_dims = _check_active_dims(active_dims)

        self.Ω = Static(
            getattr(jr, spectral_density)(
                key, *sd_args, (n_basis_fns, self.n_dims), dtype=jnp.float32
            )
        )

        self.variance = NonNegative(variance if variance else jnp.array(1.0))
        self.lengthscale = NonNegative(
            jnp.ones((self.n_dims,)) if lengthscale is None else lengthscale
        )

    def compute_features(
        self,
        x: Float[Array, "N D"],
    ) -> Float[Array, "N 2*M"]:
        z = self.compute_projection(x)
        Φ = jnp.concatenate([jnp.cos(z), jnp.sin(z)], axis=-1)
        return Φ

    @property
    def scaling(self):
        return self.variance / self.n_basis_fns


__all__ = ["RFF"]
