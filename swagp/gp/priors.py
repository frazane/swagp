import typing as tp

import jax
import jax.numpy as jnp
from flax import nnx
from jaxtyping import Array, Bool, Float

from swagp.gp.distributions import MultivariateNormal, Normal
from swagp.gp.kernels import AbstractKernel
from swagp.gp.mean_functions import AbstractMeanFunction
from swagp.gp.sampling import RandomFourierFeatures

Kernel = tp.TypeVar("Kernel", bound=AbstractKernel)
MeanFunction = tp.TypeVar("MeanFunction", bound=AbstractMeanFunction)
Distribution = Normal | MultivariateNormal


class AbstractPrior(nnx.Module, tp.Generic[MeanFunction, Kernel]):
    kernel: Kernel
    mean_function: MeanFunction


class Prior(AbstractPrior[MeanFunction, Kernel], RandomFourierFeatures):
    def __init__(
        self,
        mean_function: MeanFunction,
        kernel: Kernel,
    ):
        self.mean_function = mean_function
        self.kernel = kernel
        self.jitter = 1e-6

    def __call__(
        self,
        x: Float[Array, "N D"],
    ) -> tuple[Float[Array, "Q"], Float[Array, "Q Q"]]:
        diag = jnp.diag_indices(x.shape[0])
        mu = self.mean_function(x)
        cov = self.kernel.gram(x).at[diag].add(self.jitter)
        return mu[:, 0], cov

    def marginal(
        self,
        x: Float[Array, "N D"],
    ) -> tuple[Float[Array, "Q"], Float[Array, "Q"]]:
        """Compute the marginals of the posterior predictive distribution."""
        mu = self.mean_function(x)
        var = self.kernel.diagonal(x) + self.jitter
        return mu[:, 0], var

    def joint_dist(
        self,
        x: Float[Array, "N D"],
    ) -> MultivariateNormal:
        mu, cov = self(x)
        return MultivariateNormal(mu, cov)

    def sample(
        self,
        x: Float[Array, "N D"],
        key: jax.Array,
        n_samples: int,
        how: tp.Literal["joint", "marginal"] = "joint",
    ) -> Float[Array, "N S"]:
        if how == "joint":
            dist = self.joint_dist(x)
        elif how == "marginal":
            dist = self.marginal_dist(x)
        else:
            raise ValueError

        return dist.sample(key, (n_samples,))

    def nmll(
        self,
        x: Float[Array, "N D"],
        y: Float[Array, "N 1"],
        mask: Bool[Array, "N 1"] | None = None,
    ):
        mask = jnp.squeeze(mask) if mask is not None else None
        cdiag = jnp.diag_indices(x.shape[0])
        mu = jnp.squeeze(self.mean_function(x))
        cov = self.kernel.gram(x).at[cdiag].add(self.jitter)
        return -MultivariateNormal(mu, cov).log_prob(jnp.squeeze(y), mask=mask)


__all__ = ["Prior"]