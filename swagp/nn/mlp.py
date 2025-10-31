import typing as tp

import jax
import jax.numpy as jnp
import jax.random as jr
from flax import nnx
from jaxtyping import Array, Float

from swagp.nn.training import NeuralNetworkTraining


class Standardizer(nnx.Module):
    def __init__(self, loc: Float[Array, "D"], scale: Float[Array, "D"]):
        self.loc = list(loc)
        self.scale = list(loc)

    def __call__(self, x: Float[Array, "... D"]) -> Float[Array, "... D"]:
        return (x - jnp.asarray(self.loc)) / jnp.asarray(self.scale)

    @classmethod
    def fit(cls, x: Float[Array, "... D"]):
        axs = tuple(range(x.ndim - 1))
        return cls(x.mean(axis=axs), x.std(axis=axs))


class MLP(NeuralNetworkTraining, nnx.Module):
    def __init__(
        self,
        din: int,
        hidden: list[int],
        dout: int,
        *,
        key: jax.Array,
        aout: tp.Callable | None = None,
        activation: tp.Callable = jax.nn.tanh,
    ):
        h = [din] + hidden
        rngs = [nnx.Rngs(k) for k in jr.split(key, len(h))]
        self.hidden = [nnx.Linear(h[i], h[i + 1], rngs=rngs[i]) for i in range(len(h) - 1)]
        self.hidden = nnx.Sequential(*self.hidden)
        self.out = nnx.Linear(hidden[-1], dout, rngs=rngs[-1])
        self.aout = aout
        self.activation = activation

    def __call__(self, x: Float[Array, "... Din"]) -> Float[Array, "... Dout"]:
        for layer in self.hidden.layers:
            x = layer(x)
            x = self.activation(x)
        return self.aout(self.out(x)) if self.aout else self.out(x)


class DoubleMLP(NeuralNetworkTraining, nnx.Module):
    def __init__(
        self,
        mean_net: MLP,
        std_net: MLP,
        active_dims: list[int],
    ):
        self.mean_net = mean_net
        self.std_net = std_net
        self.active_dims = active_dims

    def __call__(
        self, x: Float[Array, "... Din"]
    ) -> tuple[Float[Array, "... 1"], Float[Array, "... 1"]]:
        mu = self.mean_net(x[..., jnp.array(self.active_dims)])
        std = self.std_net(x[..., jnp.array(self.active_dims)])
        return jnp.concatenate((mu, std), axis=-1)

__all__ = ["MLP", "DoubleMLP"]
