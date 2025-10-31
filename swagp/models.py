import typing as tp

import jax
import jax.numpy as jnp
from flax import nnx
from jaxtyping import Array, Float

import swagp.gp as gp
import swagp.nn as nn


class NeuralPostProcessing(nn.NeuralNetworkTraining, nnx.Module):
    def __init__(self, net, inv_transform_fn=None, transform_fn_derivative=None):
        self.net = net
        self.transform_fn = inv_transform_fn
        self.transform_fn_derivative = transform_fn_derivative

    def __call__(self, x: Float[Array, "... D"]) -> tuple[Float[Array, "..."]]:
        mu, sigma = jnp.array_split(self.net(x), 2, axis=-1)
        if self.transform_fn is not None:
            mu = self.transform_fn(mu)

        if self.transform_fn_derivative is not None:
            sigma = self.transform_fn_derivative(sigma)

        return mu[..., 0], jax.nn.relu(sigma[..., 0]) + 1e-4

    def marginal_dist(self, x: Float[Array, "... D"]) -> gp.Normal:
        return gp.Normal(*self(x))

    def sample(
        self, x: Float[Array, "... D"], key: jax.Array, n_samples: int
    ) -> Float[Array, "... D S"]:
        return self.marginal_dist(x).sample(key, (n_samples,))



GaussianProcessesModel = tp.TypeVar("GaussianProcessesModel", bound=gp.Posterior)
NeuralPostprocessingModel = tp.TypeVar("NeuralPostprocessingModel", bound=NeuralPostProcessing)