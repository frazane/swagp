import functools as ft
import typing as tp

import jax
import jax.numpy as jnp
import jax.random as jr
from jax.scipy.linalg import solve_triangular
from jaxtyping import Array, Bool, Float

from swagp.gp.kernels import AbstractBasisKernel, AbstractKernel
from swagp.gp.mean_functions import AbstractMeanFunction
from swagp.gp.likelihoods import AbstractLikelihood

MeanFunction = tp.TypeVar("MeanFunction", bound=AbstractMeanFunction)
Kernel = tp.TypeVar("Kernel", bound=AbstractKernel)
Likelihood = tp.TypeVar("Likelihood", bound=AbstractLikelihood)

FACTOR = 0.4



class PathwiseConditioning(tp.Generic[MeanFunction, Kernel, Likelihood]):
    kernel: Kernel
    mean_function: MeanFunction
    likelihood: Likelihood


    def functional_sample(
        self,
        xc: Float[Array, "Nc D"],
        yc: Float[Array, "Nc 1"],
        key: Array,
        /,
        n_samples: int = 51,
        n_basis_fns: int = 2000,
        *,
        yc_mask: Bool[Array, "Nc 1"] | None = None,
        ar_basis_weights: Float[Array, "S L"] | None = None,
        ar_coef: float = 0.1,
    ) -> tp.Callable[[Float[Array, "Nt D"]], Float[Array, "S Nt"]]:
        """Sample from the posterior using pathwise conditioning"""

        cdiag = jnp.diag_indices((nc := xc.shape[0]))
        approx_kernel = self.kernel.as_rff(n_basis_fns, key=key)
        scaling = jnp.sqrt(approx_kernel.scaling)

        basis_weights = jr.normal(
            key, (n_samples, 2 * approx_kernel.n_basis_fns)
        ) # [S, L]

        if ar_basis_weights is not None:
            basis_weights *= 1 - ar_coef
            basis_weights += ar_coef * ar_basis_weights

        mc = self.mean_function(xc)  # [Nc, 1]
        mc += (scaling * approx_kernel.compute_features(xc)) @ basis_weights.T  # [Nc, S]
        obs_noise_var = self.likelihood.obs_noise_var(yc)
        yc = self.likelihood.transform(yc + jr.normal(key, yc.shape) * self.likelihood.obs_noise_std)
        Kcc = self.kernel.gram(xc).at[cdiag].add(jnp.squeeze(obs_noise_var))

        if yc_mask is not None:
            obs_noise_var = jnp.where(yc_mask, 0.0, obs_noise_var)
            yc = jnp.where(yc_mask, 0.0, yc)
            mc = jnp.where(yc_mask, 0.0, mc)
            Kcc_masked = jnp.where(yc_mask + yc_mask.T, 0.0, Kcc)
            Kcc = jnp.where(jnp.diag(yc_mask[..., 0]), 1 / (2 * jnp.pi), Kcc_masked)

        
        Kcc_inv = jnp.linalg.inv(Kcc)
        canonical_weights = Kcc_inv @ (yc - mc)  # [S, Nc]

        @jax.jit
        def sample_fn(xq: Float[Array, "Nq D"]) -> Float[Array, "S Nq"]:
            Φq = scaling * approx_kernel.compute_features(xq)
            Kcq = self.kernel.cross_covariance(xc, xq)

            if yc_mask is not None:
                Kcq = jnp.where(yc_mask * jnp.ones((1, xq.shape[0]), dtype=bool), 0.0, Kcq)

            out = (
                self.mean_function(xq).T
                + basis_weights @ Φq.T
                + canonical_weights.T @ Kcq
            )    

            return self.likelihood.inv_transform(out) + jr.normal(key, out.shape) * self.likelihood.obs_noise_std
        
        return sample_fn, basis_weights
    

class RandomFourierFeatures(tp.Generic[MeanFunction, Kernel]):
    kernel: Kernel
    mean_function: MeanFunction
    obs_noise_std: Float[Array, ""]


    def functional_sample(
        self,
        key: Array,
        /,
        n_samples: int = 51,
        n_basis_fns: int = 2000,
        *,
        ar_basis_weights: Float[Array, "S L"] | None = None,
        ar_coef: float = 0.1,
    ) -> tp.Callable[[Float[Array, "Nt D"]], Float[Array, "S Nt"]]:
        """Sample from the posterior using pathwise conditioning"""

        approx_kernel = self.kernel.as_rff(n_basis_fns, key=key)
        scaling = jnp.sqrt(approx_kernel.scaling)
        basis_weights: Float[Array, "S L"] = jr.normal(
            key, (n_samples, 2 * approx_kernel.n_basis_fns)
        )

        if ar_basis_weights is not None:
            basis_weights *= 1 - ar_coef
            basis_weights += ar_coef * ar_basis_weights

        @jax.jit
        def sample_fn(xq: Float[Array, "Nq D"]) -> Float[Array, "S Nq"]:
            Φq = scaling * approx_kernel.compute_features(xq)  # (Nt L)

            return (
                self.mean_function(xq).T  # (1 Nt)
                + basis_weights @ Φq.T  # (S L) x (L Nt) -> (S Nt)
            )

        return sample_fn, basis_weights

