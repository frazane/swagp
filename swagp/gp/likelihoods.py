import jax.numpy as jnp
from jaxtyping import Array, Float
from flax import nnx

from swagp.gp.params import Param, NonNegative, _init_check_params

class AbstractLikelihood(nnx.Module):
    
    def __init__(self, obs_noise_std: float | nnx.Variable[float]):

        self.obs_noise_std = _init_check_params(obs_noise_std, NonNegative, 1.0)
    
    def obs_noise_var(self, y: Float[Array, "... Din"]) -> Float[Array, "..."]:
        raise NotImplementedError
    
    def transform(self, y: Float[Array, "... Dout"]) -> Float[Array, "... Dout"]:
        raise NotImplementedError
    
    def inv_transform(self, y: Float[Array, "... Dout"]) -> Float[Array, "... Dout"]:
        raise NotImplementedError
    
class GaussianLikelihood(AbstractLikelihood):
    
    def obs_noise_var(self, x: Float[Array, "... Din"]) -> Float[Array, ""]:
        return self.obs_noise_std ** 2
    
    def transform(self, y: Float[Array, "... Dout"]) -> Float[Array, "... Dout"]:
        return y

    def inv_transform(self, y: Float[Array, "... Dout"]) -> Float[Array, "... Dout"]:
        return y

class TransformedGaussianLikelihood(AbstractLikelihood):
    
    def __init__(
        self,
        obs_noise_std: float | nnx.Variable[float],
        a: float | nnx.Variable[float] = 4.2,
        b: float | nnx.Variable[float] = 0.6,
        c: float | nnx.Variable[float] = 1.0,

    ):  
        
        self.a = _init_check_params(a, Param)
        self.b = _init_check_params(b, Param)
        self.c = _init_check_params(c, Param)


        super().__init__(obs_noise_std)
    
    def obs_noise_var(self, y: Float[Array, "... Din"]) -> Float[Array, "N 1"]:
        """Compute the observation noise variance in the transformed space"""
        return (self.obs_noise_std * self.transform_derivative(y)) ** 2

    def inv_transform(self, z):
        y = self.a / (self.c + jnp.exp(-self.b * z))
        return y

    def transform(self, y):
        y = jnp.clip(y, 1e-3, 70.0)
        z = - jnp.log(self.a / y - self.c) / self.b
        return z
    
    def transform_derivative(self, y):
        y += 1e-3
        return self.a / (self.b * y * (self.a - self.c * y))

__all__ = ["AbstractLikelihood", "GaussianLikelihood", "TransformedGaussianLikelihood"]