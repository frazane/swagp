import typing as tp

import jax
import jax.numpy as jnp
from flax import nnx
from jax.scipy.linalg import solve, solve_triangular, inv
from jaxtyping import Array, Bool, Float

from swagp.gp.distributions import MultivariateNormal, Normal
from swagp.gp.kernels import AbstractKernel
from swagp.gp.likelihoods import AbstractLikelihood
from swagp.gp.mean_functions import AbstractMeanFunction
from swagp.gp.params import NonNegative, _init_check_params
from swagp.gp.priors import Prior
from swagp.gp.sampling import PathwiseConditioning
from swagp.gp.training import MetaTrainingMixin, TrainingMixin

MeanFunction = tp.TypeVar("MeanFunction", bound=AbstractMeanFunction)
Kernel = tp.TypeVar("Kernel", bound=AbstractKernel)
Likelihood = tp.TypeVar("Likelihood", bound=AbstractLikelihood)
Distribution = Normal | MultivariateNormal

FACTOR = 0.9

class AbstractPosterior(nnx.Module, tp.Generic[MeanFunction, Kernel, Likelihood]):
    kernel: Kernel
    mean_function: MeanFunction
    likelihood: Likelihood


class Posterior(
    AbstractPosterior[MeanFunction, Kernel, Likelihood],
    PathwiseConditioning,
    TrainingMixin,
    MetaTrainingMixin,
):
    def __init__(
        self,
        mean_function: MeanFunction,
        kernel: Kernel,
        likelihood: Likelihood,
    ):
        self.mean_function = mean_function
        self.kernel = kernel
        self.likelihood = likelihood

        self.jitter = 2e-6

    def __call__(
        self,
        xq: Float[Array, "Q D"],
        xc: Float[Array, "C D"],
        yc: Float[Array, "C 1"],
        yc_mask: Bool[Array, "C 1"] | None = None,
    ) -> tuple[Float[Array, "Q"], Float[Array, "Q Q"]]:
        qdiag = jnp.diag_indices(xq.shape[0])
        yc, mc, Kct, Kcc_inv_Kct = self._solve(xq, xc, yc, yc_mask)
        mq = self.mean_function(xq)
        Kqq = self.kernel.gram(xq).at[qdiag].add(self.jitter)

        yc = self.likelihood.transform(yc)
        mq += Kcc_inv_Kct @ (yc - mc)
        Kqq -= Kcc_inv_Kct @ Kct
        return mq[:, 0], Kqq

    def marginal(
        self,
        xq: Float[Array, "Q D"],
        xc: Float[Array, "C D"],
        yc: Float[Array, "C 1"],
        yc_mask: Bool[Array, "C 1"] | None = None,
    ) -> tuple[Float[Array, "Q"], Float[Array, "Q"]]:
        """Compute the marginals of the posterior predictive distribution."""
        yc, mc, Kct, Kcc_inv_Kct = self._solve(xq, xc, yc, yc_mask)
        yc = self.likelihood.transform(yc)
        mq = self.mean_function(xq)
        mq += Kcc_inv_Kct @ (yc - mc)
        Kqq_diag = self.kernel.diagonal(xq)
        Kqq_diag -= jnp.einsum("qc,cq -> q", Kcc_inv_Kct, Kct)
        obs_var = self.likelihood.obs_noise_var(self.likelihood.inv_transform(jnp.squeeze(mq)))
        return mq[:, 0], Kqq_diag + obs_var + 1e-5

    def latent_dist(self, xq, xc, yc, yc_mask) -> Distribution:
        mq, Kqq = self(xq, xc, yc, yc_mask)
        return MultivariateNormal(mq, Kqq)

    def pred_dist(self, xq, xc, yc, yc_mask) -> Distribution:
        q_diag = jnp.diag_indices(xq.shape[0])
        mq, Kqq = self(xq, xc, yc, yc_mask=yc_mask)
        obs_var = self.likelihood.obs_noise_var(jnp.squeeze(mq))
        return MultivariateNormal(mq, Kqq.at[q_diag].add(self.likelihood.obs_noise_var(obs_var)))

    def latent_sample(self, xq, xc, yc, yc_mask, *, key, shape=()):
        return self.latent_dist(xq, xc, yc, yc_mask).sample(key, shape)

    def pred_sample(self, xq, xc, yc, yc_mask, *, key, shape=()):
        pred_dist = self.pred_dist(xq, xc, yc, yc_mask)
        out = self.likelihood.inv_transform(pred_dist.sample(key, shape))
        return out + self.likelihood.obs_noise_std * jax.random.normal(key, out.shape)
    
    def marginal_sample(self, key: jax.Array, shape: tuple, xq, xc, yc, yc_mask):
        cov, var = self.marginal(xq, xc, yc, yc_mask)
        out = self.likelihood.inv_transform(Normal(cov, jnp.sqrt(var)).sample(key, shape))
        return out + self.likelihood.obs_noise_std * jax.random.normal(key, out.shape)

    def nmll(
        self,
        x: Float[Array, "N D"],
        y: Float[Array, "N 1"],
        mask: Bool[Array, "N 1"] | None = None,
    ):
        """Negative marginal log likelihood."""
        mask = jnp.squeeze(mask) if mask is not None else None
        cdiag = jnp.diag_indices(x.shape[0])
        mu = jnp.squeeze(self.mean_function(x))
        obs_var = self.likelihood.obs_noise_var(jnp.squeeze(y))
        y = jnp.squeeze(self.likelihood.transform(y))
        y = jnp.where(mask, mu, y)
        cov = self.kernel.gram(x).at[cdiag].add(obs_var)
        return -MultivariateNormal(mu, cov).log_prob(y, mask=mask)

    def loocv(
        self,
        x: Float[Array, "N D"],
        y: Float[Array, "N 1"],
        mask: Bool[Array, "N 1"] | None = None,
    ):
        """Leave-one-out log predictive probability, aka pseudo-likelihood."""
        
        cdiag = jnp.diag_indices(x.shape[0])
        mu = self.mean_function(x) # [N, 1]
        y = jnp.where(mask, self.likelihood.inv_transform(mu), y) # [N, 1]
        obs_var = self.likelihood.obs_noise_var(jnp.squeeze(y)) # [N]
        obs_var = jnp.where(mask[...,0], 1e-6, obs_var) # [N]
        y = self.likelihood.transform(y) # [N, 1]

        Kxx = self.kernel.gram(x) # [N, N]
        sigma = Kxx.at[cdiag].add(obs_var + 1e-6) # [N, N]

        sigma_masked = jnp.where(mask + mask.T, 0.0, sigma) # [N, N]
        sigma = jnp.where(jnp.diag(mask[..., 0]), 1 / (2 * jnp.pi), sigma_masked) # [N, N]
        
        sigma_inv = inv(sigma)
        sigma_inv_diag = jnp.diagonal(sigma_inv)[:, None]  # [N, 1]

        loocv_means = jnp.squeeze(y - (sigma_inv @ (y - mu)) / sigma_inv_diag) # [N]
        loocv_stds = jnp.squeeze(jnp.sqrt(1.0 / sigma_inv_diag)) # [N]

        return -jnp.sum(Normal(loocv_means, loocv_stds).log_prob(jnp.squeeze(y))) # []
    

    @property
    def prior(self):
        return Prior(self.mean_function, self.kernel)


    def _solve(self, xt, xc, yc, ycm):

        cdiag = jnp.diag_indices(xc.shape[0])

        # compute mean function
        mc = self.mean_function(xc)

        # compute gram matrix and add obs noise
        Kcc = self.kernel.gram(xc).at[cdiag].add(self.jitter)
        obs_var = self.likelihood.obs_noise_var(yc)
        sigma = Kcc.at[cdiag].add(jnp.squeeze(obs_var))

        # cross covariance
        Kct = self.kernel.cross_covariance(xc, xt)
        
        # mask missing data
        if ycm is not None:
            mc, yc, sigma, Kct = _mask_data(ycm, mc, yc, sigma, Kct)
        
        # solve
        Kcc_inv_Kct = solve(sigma, Kct, assume_a="pos").T
        
        return yc, mc, Kct, Kcc_inv_Kct


def _mask_data(mask, mc, yc, sigma, Kcq):
    nq = Kcq.shape[-1]
    yc = jnp.where(mask, 0.0, yc)
    mc = jnp.where(mask, 0.0, mc)
    sigma_masked = jnp.where(mask + mask.T, 0.0, sigma)
    sigma = jnp.where(jnp.diag(mask[..., 0]), 1 / (2 * jnp.pi), sigma_masked)
    Kcq = jnp.where(mask * jnp.ones((1, nq), dtype=bool), 0.0, Kcq)
    return mc, yc, sigma, Kcq


__all__ = ["Posterior", "AbstractPosterior"]