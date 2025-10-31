import abc
import typing as tp

import jax
import jax.numpy as jnp
from flax import nnx
from jaxtyping import Array, Float

from swagp.gp.params import NonNegative

JITTER = 1e-6

Kernel = tp.TypeVar("Kernel", bound="AbstractKernel")

class AbstractKernel(nnx.Module):
    n_dims: int
    active_dims: list[int]

    @abc.abstractmethod
    def gram(self, x: Float[Array, "N D"]) -> Float[Array, "N N"]:
        ...

    @abc.abstractmethod
    def diagonal(self, x: Float[Array, "N D"]) -> Float[Array, "N N"]:
        ...

    @abc.abstractmethod
    def cross_covariance(
        self, x1: Float[Array, "N D"], x2: Float[Array, "N_ D"]
    ) -> Float[Array, "N_ N"]:
        ...

    def as_rff(self, n_basis_fns: int, *, key: jax.Array) -> "AbstractBasisKernel":
        raise NotImplementedError

class AbstractStationaryKernel(AbstractKernel):
    variance: NonNegative[Float[Array, ""]]
    lengthscale: NonNegative[Float[Array, "D"] | Float[Array, ""]]

    def as_rff(self, n_basis_fns: int, *, key: jax.Array) -> "AbstractBasisKernel":
        ...

class AbstractBasisKernel(AbstractStationaryKernel):
    n_basis_fns: int
    Ω: Float[Array, "M D"]

    @abc.abstractmethod
    def compute_projection(
        self,
        x: Float[Array, "N D"],
    ) -> Float[Array, "N M"]:
        ...

    @abc.abstractmethod
    def compute_features(
        self,
        x: Float[Array, "N D"],
    ) -> Float[Array, "N 2*M"]:
        ...

    @abc.abstractproperty
    def scaling(self):
        pass



class KernelBase(AbstractKernel):
    def gram(self, x: Float[Array, "N D"]) -> Float[Array, "N N"]:
        return (
            dense_cross_covariance(self, x, x)
            .astype(jnp.float64)
            .at[jnp.diag_indices(x.shape[0])]
            .add(JITTER)
        )

    def diagonal(self, x: Float[Array, "N D"]) -> Float[Array, "N"]:
        return jax.vmap(self)(x, x) + JITTER

    def cross_covariance(
        self, x1: Float[Array, "N D"], x2: Float[Array, "N_ N"]
    ) -> Float[Array, "N N_"]:
        return dense_cross_covariance(self, x1, x2)


class BasisKernelBase(AbstractBasisKernel):
    def compute_projection(self, x: Float[Array, "N D"]) -> Float[Array, "N M"]:
        x = x[:, self.active_dims] / self.lengthscale[None]
        return jnp.matmul(x, self.Ω.value.T)

    def diagonal(self, x: Float[Array, "N D"]) -> Float[Array, "N"]:
        Φ = self.compute_features(x)
        return self.scaling * jnp.einsum("nm,mn -> n", Φ, Φ.T) + JITTER

    def cross_covariance(
        self, x1: Float[Array, "N D"], x2: Float[Array, "N_ D"]
    ) -> Float[Array, "N N_"]:
        Φ_1 = self.compute_features(x1)
        Φ_2 = self.compute_features(x2)
        return self.scaling * jnp.matmul(Φ_1, Φ_2.T)

    def gram(self, x: Float[Array, "N D"]) -> Float[Array, "N N"]:
        Φ = self.compute_features(x)
        return self.scaling * (Φ @ Φ.T).astype(jnp.float64).at[
            jnp.diag_indices(x.shape[0])
        ].add(JITTER)




def dense_cross_covariance(
    kernel: "AbstractKernel", x1: Float[Array, "N D"], x2: Float[Array, "N_ D"]
) -> Float[Array, "N_ N"]:
    return jax.vmap(jax.vmap(kernel, in_axes=(None, 0)), in_axes=(0, None))(x1, x2)


def _squared_distance(x1, x2):
    return jnp.sum((x1 - x2) ** 2)


def _euclidean_distance(x1, x2):
    return jnp.sqrt(jnp.maximum(_squared_distance(x1, x2), 1e-36))


@tp.overload
def _check_active_dims(active_dims: list[int]) -> list[int]:
    ...


@tp.overload
def _check_active_dims(active_dims: int) -> slice:
    ...


def _check_active_dims(active_dims: list[int] | int):
    if isinstance(a := active_dims, list):
        return len(a), active_dims
    elif isinstance(a, int):
        return a, slice(None)
    else:
        raise ValueError


__all__ = [
    "AbstractKernel",
    "KernelBase",
    "AbstractBasisKernel",
]
