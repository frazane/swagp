import typing as tp

import jax
import jax.numpy as jnp
from flax import nnx
from jaxtyping import Array, Float

from swagp.gp.kernels.base import (
    AbstractBasisKernel,
    AbstractKernel,
    AbstractStationaryKernel,
    BasisKernelBase,
    KernelBase,
    _check_active_dims,
)

Kernel = tp.TypeVar("Kernel", bound=AbstractKernel)
StationaryKernel = tp.TypeVar("StationaryKernel", bound=AbstractKernel)
BasisKernel = tp.TypeVar("BasisKernel", bound=AbstractBasisKernel)

class NeuralMapKernel(KernelBase):
    """Deep kernel: a kernel preceded by a neural network map."""

    def __init__(
        self,
        net: nnx.Module,
        kernel: StationaryKernel,
        active_dims: list[int] | int,
    ) -> None:
        self.net = net
        self.kernel = kernel
        self.n_dims, self.active_dims = _check_active_dims(active_dims)

    def __call__(
        self, x1: Float[Array, "D"], x2: Float[Array, "D"]
    ) -> Float[Array, ""]:
        idx = jnp.array(self.active_dims)
        return self.kernel(self.net(x1[idx]), self.net(x2[idx]))

    def as_rff(self, n_basis_fns: int, *, key: jax.Array):
        return NeuralMapBasisKernel(
            self.net, self.kernel.as_rff(n_basis_fns, key=key), self.active_dims
        )

    @property
    def variance(self):
        if isinstance(self.kernel, AbstractStationaryKernel):
            return self.kernel.variance
        else:
            raise ValueError


class NeuralMapBasisKernel(BasisKernelBase):
    """Deep RFF-approximated kernel."""

    def __init__(
        self, net: nnx.Module, kernel: BasisKernel, active_dims: list[int] | int
    ) -> None:
        self.net = net
        self.kernel = kernel
        self.n_dims, self.active_dims = _check_active_dims(active_dims)
        self.n_basis_fns = self.kernel.n_basis_fns

    def compute_projection(self, x: Float[Array, "N D"]) -> Float[Array, "N M"]:
        return self.kernel.compute_projection(self.net(x[:, self.active_dims]))

    def compute_features(
        self,
        x: Float[Array, "N D"],
    ) -> Float[Array, "N 2*M"]:
        z = self.compute_projection(x)
        Φ = jnp.concatenate([jnp.cos(z), jnp.sin(z)], axis=-1)
        return Φ

    @property
    def scaling(self):
        return self.kernel.scaling

    @property
    def variance(self):
        if isinstance(self.kernel, AbstractStationaryKernel):
            return self.kernel.variance
        else:
            raise ValueError
        
    @property
    def Ω(self):
        return self.kernel.Ω
    
    @property
    def lengthscale(self):
        return self.kernel.lengthscale

    @property
    def variance(self):
        return self.kernel.variance
    

class ScaledKernel(tp.Generic[Kernel], KernelBase):
    """Scaled (by input-dependent value) kernel.

    It's equivalent to the product of a kernel with a Linear kernel
    with a single input dimension.

    """
    kernel: Kernel

    def __init__(
        self,
        kernel: Kernel,
        scaler: nnx.Module | float,
        active_dims: list[int],
    ) -> None:
        self.kernel = kernel
        self.scaler = scaler
        self.active_dims = (active_dims,)

    def __call__(
        self,
        x1: Float[Array, "D"],
        x2: Float[Array, "D"],
    ) -> Float[Array, ""]:
        scaling = self.scaler(x1[self.active_dims]) * self.scaler(x2[self.active_dims])
        return scaling[0] * self.kernel(x1, x2)

    def as_rff(self, n_basis_fns: int, *, key: jax.Array):
        return ScaledBasisKernel(
            self.kernel.as_rff(n_basis_fns, key=key),
            scaler=self.scaler,
            active_dims=self.active_dims,
        )

class ScaledBasisKernel(BasisKernelBase):
    """Scaled (by input-dependent value) RFF-approximated kernel."""

    def __init__(
        self,
        basis_kernel: BasisKernel,
        scaler: nnx.Module,
        active_dims: list[int],
    ) -> None:
        self.basis_kernel = basis_kernel
        self.scaler = scaler
        self.active_dims = active_dims
        self.n_basis_fns = basis_kernel.n_basis_fns

    def compute_features(
        self,
        x: Float[Array, "N D"],
    ) -> Float[Array, "N 2*M"]:
        scaling = self.scaler(x[:, self.active_dims])
        Φ = self.basis_kernel.compute_features(x) * scaling[0]
        return Φ

    @property
    def scaling(self):
        return self.basis_kernel.scaling


class ProductKernel(nnx.Dict[Kernel], KernelBase):
    """Product of multiple kernels."""

    def __getitem__(self, key: str) -> Kernel:
        return getattr(self, key)

    def __call__(self, x1, x2):
        return jnp.prod(jnp.stack([k(x1, x2) for k in self._kernels_map.values()]))

    @property
    def _kernels_map(self):
        return {k: v for k, v in self.items() if isinstance(v, AbstractKernel)}

    def as_rff(self, n_basis_fns: int, *, key: jax.Array):
        out_kernels = {}
        for k, v in self._kernels_map.items():
            out_kernels[k] = v.as_rff(n_basis_fns, key=key)
        return ProductBasisKernel(out_kernels)


class ProductBasisKernel(nnx.Dict, BasisKernelBase):
    """Product of RFF-approximated stationary, shift-invariant kernels."""


    @property
    def _kernels_map(self) -> dict[str, AbstractBasisKernel]:
        return {k: v for k, v in self.items() if isinstance(v, AbstractBasisKernel)}

    def compute_features(self, x: Float[Array, "N D"]) -> Float[Array, "N 2*M"]:
        z = jnp.zeros((x.shape[0], self.n_basis_fns))
        for k in self._kernels_map.values():
            z += k.compute_projection(x)
        Φ = jnp.concatenate([jnp.cos(z), jnp.sin(z)], axis=-1)
        return Φ

    @property
    def scaling(self):
        n = len(self._kernels_map)
        v = 1.0
        for k in self._kernels_map.values():
            v *= k.variance
        return ((v * n) ** 1 / n) / self.n_basis_fns

    @property
    def n_basis_fns(self):
        n_basis_fns = set([k.n_basis_fns for k in self._kernels_map.values()])
        if len(n_basis_fns) > 1:
            raise ValueError("Combined kernels must have the same number of Fourier features.")
        return list(n_basis_fns)[0]



class SumKernel(nnx.Dict[Kernel], KernelBase):
    """Sum of multiple kernels."""

    def __getitem__(self, key: str) -> Kernel:
        return getattr(self, key)

    def __call__(self, x1, x2):
        return jnp.sum(jnp.stack([k(x1, x2) for k in self._kernels_map.values()]))

    @property
    def _kernels_map(self):
        return {k: v for k, v in self.items() if isinstance(v, AbstractKernel)}


    def as_rff(self, n_basis_fns: int, *, key: jax.Array):
        n_kernels = len(self._kernels_map)
        if n_basis_fns % n_kernels != 0:
            raise ValueError("Number of basis functions must be divisible by the number of kernels.")

        out_kernels = {}
        for k, v in self._kernels_map.items():
            out_kernels[k] = v.as_rff(int(n_basis_fns / n_kernels), key=key)
        return SumBasisKernel(out_kernels)
    

class SumBasisKernel(nnx.Dict[Kernel], BasisKernelBase):
    """Sum of RFF-approximated shift-invariant kernels."""


    @property
    def _kernels_map(self) -> dict[str, AbstractBasisKernel]:
        return {k: v for k, v in self.items() if isinstance(v, AbstractBasisKernel)}
    

    def compute_features(self, x: Float[Array, "N D"]) -> Float[Array, "N 2*M"]:
        Ω = jnp.concatenate([k.Ω / k.lengthscale for k in self._kernels_map.values()])
        z = jnp.matmul(x, Ω.T)
        Φ = jnp.concatenate([jnp.cos(z), jnp.sin(z)], axis=-1)
        return Φ

    @property
    def scaling(self):
        v = jnp.mean(jnp.stack([k.variance for k in self._kernels_map.values()]), axis=0)
        return v / self.n_basis_fns

    @property
    def n_basis_fns(self):
        n_basis_fns = set([k.n_basis_fns for k in self._kernels_map.values()])
        if len(n_basis_fns) > 1:
            raise ValueError("Combined kernels must have the same number of Fourier features.")
        return list(n_basis_fns)[0]

__all__ = [
    "NeuralMapKernel",
    "NeuralMapBasisKernel",
    "ScaledKernel",
    "ScaledBasisKernel",
    "ProductKernel",
    "ProductBasisKernel",
    "SumKernel",
]
