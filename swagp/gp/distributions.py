import jax
import jax.numpy as jnp
import jax.random as jr
import jax.scipy.stats as jsp
from jax.scipy.linalg import solve_triangular
from jaxtyping import Array, Bool, Float


class Normal:
    def __init__(self, loc: Float[Array, "*N"], scale: Float[Array, "*N"]):
        if loc.shape != scale.shape:
            raise ValueError("loc and scale parameters have different shapes!")

        self.loc = loc.astype(jnp.float32)
        self.scale = scale.astype(jnp.float32)

    def sample(self, key: Array, shape: tuple = ()):
        shape = self.loc.shape + shape
        z = jr.normal(key, shape=shape, dtype=jnp.float32)
        return z * self.scale[..., None] + self.loc[..., None]

    def log_prob(self, value: Float[Array, "*N"]) -> Float[Array, "*N"]:
        return jsp.norm.logpdf(value, loc=self.loc, scale=self.scale)

    def prob(self, value: Float[Array, "*N"]) -> Float[Array, "*N"]:
        return jsp.norm.pdf(value, loc=self.loc, scale=self.scale)

    def quantile(self, q: Float[Array, "Q"] | float) -> Float[Array, "*N Q"]:
        return jsp.norm.ppf(q, self.loc, self.scale)

    def cdf(self, x: Float[Array, "N"] | float) -> Float[Array, "*N"]:
        return jsp.norm.cdf(x, self.loc, self.scale)

class MultivariateNormal:
    def __init__(self, loc: Float[Array, "N"], cov: Float[Array, "N N"]):
        self.loc = loc
        self.cov = cov
        self.scale_tril = jnp.linalg.cholesky(cov)

    def sample(self, key: Array, shape: tuple = ()):
        shape = shape + self.loc.shape
        z = jax.random.normal(key, shape=shape)
        return jnp.einsum("ij,...j->...i", self.scale_tril, z) + self.loc

    def log_prob(self, y: Float[Array, "N"], mask: Bool[Array, "N"] | None = None):
        mu = self.loc
        sigma = self.cov
        n = mu.shape[-1]
        if mask is not None:
            y = jnp.where(mask, 0.0, y)
            mu = jnp.where(mask, 0.0, mu)
            sigma_masked = jnp.where(mask[None] + mask[:, None], 0.0, sigma)
            sigma = jnp.where(jnp.diag(mask), 1 / (2 * jnp.pi), sigma_masked)
        diff = y - mu

        L: Float[Array, "N N"] = jnp.linalg.cholesky(sigma)

        return -0.5 * (
            n * jnp.log(2.0 * jnp.pi)
            + 2.0 * jnp.sum(jnp.log(jnp.diag(L)))
            + diff.T @ solve_triangular(L.T, solve_triangular(L, diff, lower=True))
        )

    def masked_log_prob(self, value: Float[Array, "N"], mask: Bool[Array, "N"]):
        mask = jnp.isnan(value)
        return jsp.multivariate_normal.logpdf(
            value[~mask], mean=self.loc[~mask], cov=self.cov[~mask][:, ~mask]
        )

    def prob(self, value: Float[Array, "N"]):
        return jsp.multivariate_normal.pdf(value, mean=self.loc, cov=self.cov)


Distribution = Normal | MultivariateNormal


__all__ = ["Normal", "MultivariateNormal", "Distribution"]
