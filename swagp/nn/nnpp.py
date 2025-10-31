
import typing as tp
import functools as ft

import jax
import jax.random as jr 
import jax.numpy as jnp
from tqdm.auto import tqdm
import optax as ox
import scoringrules as sr
from flax import nnx
from jaxtyping import Array, Float

import swagp.nn as nn
import swagp.gp as gp


class NeuralPostProcessing(nnx.Module):
    def __init__(self, net):
        self.net = net

    def __call__(self, x: Float[Array, "... D"]) -> tuple[Float[Array, "..."]]:
        mu, sigma = jnp.array_split(self.net(x), 2, axis=-1)
        return mu[..., 0], jax.nn.relu(sigma[..., 0]) + 1e-3

    def marginal_dist(self, x: Float[Array, "... D"]) -> gp.Normal:
        return gp.Normal(*self(x))

    def sample(
        self, x: Float[Array, "... D"], key: jax.Array, n_samples: int
    ) -> Float[Array, "... D S"]:
        return self.marginal_dist(x).sample(key, (n_samples,))

    def fit(
        self: tp.Self,
        x_train: Float[Array, "N Din"],
        y_train: Float[Array, "N Dout"],
        val_data: tuple[Float[Array, "N Din"], Float[Array, "N Dout"]],
        /,
        key: Array,
        opt: ox.GradientTransformation,
        *,
        batch_size: int = 32,
        n_steps: int = 400,
        verbose: bool = True,
    ) -> tuple[tp.Self, dict[str, Array]]:
        x_train, y_train = map(jnp.asarray, (x_train, y_train))
        val_data = tuple(map(jnp.asarray, val_data))

        train_dl = dataloader(
            x_train,
            y_train,
            batch_size=batch_size,
            key=key,
            shuffle=True,
        )

        moduledef, params = nnx.split(self)

        def train_step(params, opt_state, batch):
            x, y = batch
            y = y[..., 0]
            mask = ~jnp.isnan(y)
            y = jnp.where(mask, y, 0.0)

            def loss_fn(params):
                y_pred = nnx.merge(moduledef, params)(x)
                loss = sr.crps_normal(y, *y_pred, backend="jax")
                return jnp.mean(loss, where=mask)

            value, grads = jax.value_and_grad(loss_fn)(params)
            updates, opt_state = opt.update(grads, opt_state, params)
            params = ox.apply_updates(params, updates)
            return params, opt_state, value
        
        def val_step(params, data):
            x, y = data
            y_pred = nnx.merge(moduledef, params)(x)
            crps = jnp.nanmean(sr.crps_normal(y[..., 0], *y_pred, backend="jax"))
            return {"val_loss": crps}
        
        iter_keys = jr.split(key, n_steps)

        history = []
        pbar = tqdm(iter_keys, desc="Training") if verbose else iter_keys
        es_count = 0; best_val_loss = jnp.inf
        opt_state = opt.init(params)
        for i, k in enumerate(pbar):
            k, _ = jr.split(k)
            params, opt_state, train_loss = train_step(params, opt_state, next(train_dl))
            log = val_step(params, val_data)
            if log["val_loss"] < best_val_loss:
                best_val_loss = log["val_loss"]
                es_count = 0
            else:
                es_count += 1
                if es_count > 1000:
                    print("Training stopped early due to early stopping. Best val loss:", best_val_loss)
                    break
            log["loss"] = train_loss
            pbar.set_postfix({k: f"{v:.3f}" for k, v in log.items()})
            history.append(log)
        
        history = jax.tree_map(lambda *xs: list(xs), *history)
        history = jax.tree_util.tree_map(
            lambda x: jnp.asarray(x), history, is_leaf=lambda x: isinstance(x, list)
            )

        model = nnx.merge(moduledef, params)

        return model, history



def dataloader(x, y, batch_size, *, key, shuffle=True):
    dataset_size = x.shape[0]
    indices = jnp.arange(dataset_size)
    perm = indices
    while True:
        if shuffle:
            perm = jr.permutation(key, indices)
        (key,) = jr.split(key, 1)
        start = 0
        end = batch_size
        while end < dataset_size:
            batch_perm = perm[start:end]
            yield jnp.array(x[batch_perm]), jnp.array(y[batch_perm])
            start = end
            end = start + batch_size