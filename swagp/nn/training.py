import functools as ft
import typing as tp

import jax
import jax.numpy as jnp
import jax.random as jr
import optax as ox
import scoringrules as sr
from flax import nnx
from jaxtyping import Array, Float

from swagp._vscan import vscan

sr.register_backend("jax")

class NeuralNetworkTraining(nnx.Module):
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

        params, moduledef = self.split()
        train_state = nnx.TrainState(
            moduledef,
            params=params,
            tx=opt,
        )

        iter_keys = jr.split(key, n_steps)

        def step(carry, key):
            key, _ = jr.split(key)
            carry, train_loss = self.train_step(carry, next(train_dl))
            log = self.val_step(carry, val_data)
            log["crps"] = train_loss
            return carry, log

        scan = vscan if verbose else jax.lax.scan
        train_state, history = scan(step, train_state, (iter_keys))
        model = moduledef.merge(train_state.params)

        return model, history

    @ft.partial(jax.jit, static_argnums=0)
    def train_step(self, state: nnx.TrainState, batch):
        x, y = batch
        y = y[..., 0]
        mask = ~jnp.isnan(y)
        y = jnp.where(mask, y, 0.0)

        def loss_fn(params):
            y_pred, _ = state.apply(params)(x)
            loss = sr.crps_normal(*y_pred, y, backend="jax")
            return jnp.mean(loss, where=mask)

        value, grads = jax.value_and_grad(loss_fn)(state.params)
        state = state.apply_gradients(grads=grads)
        return state, value

    @ft.partial(jax.jit, static_argnums=0)
    def val_step(self, state: nnx.TrainState, data):
        x, y = data
        y_pred, _ = state.apply("params")(x)
        crps = jnp.nanmean(sr.crps_normal(*y_pred, y[..., 0], backend="jax"))
        return {"val_crps": crps}
    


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


__all__ = [ 
    "NeuralNetworkTraining",
]