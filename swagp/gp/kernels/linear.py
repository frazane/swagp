from jaxtyping import Array, Float

from swagp.gp.kernels.base import KernelBase, _check_active_dims
from swagp.gp.params import NonNegative, _init_check_params

JITTER = 1e-6


class Linear(KernelBase):
    def __init__(
        self, active_dims: list[int] | int,
        *,
        variance: Float[Array, ""] | None = None,
    ):
        self.n_dims, self.active_dims = _check_active_dims(active_dims)

        self.variance = _init_check_params(variance if variance else 1.0, NonNegative)

    def __call__(
        self, x1: Float[Array, "D"], x2: Float[Array, "D"]
    ) -> Float[Array, ""]:
        return self.variance * (x1[(self.active_dims,)] @ x2[(self.active_dims,)])

__all__ = ["Linear"]