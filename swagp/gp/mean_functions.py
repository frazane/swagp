import abc
import functools as ft
import typing as tp

import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float
from flax import nnx
import optax as ox
import numpy as np
from tqdm.auto import tqdm

from swagp.gp.params import Param, _init_check_params


class AbstractMeanFunction(nnx.Module):

    active_dims: list[int]
    transform = tp.Callable

    @abc.abstractmethod
    def __call__(self, x: Float[Array, "D"]) -> Float[Array, "1"]:
        ...


class NeuralMeanFunction(AbstractMeanFunction):
    def __init__(self, net: nnx.Module, active_dims: list[int], inv_transform_fn=None):
        self.net = net
        self.active_dims = active_dims
        self.inv_transform = inv_transform_fn

    def __call__(self, x: jax.Array) -> jax.Array:
        out = self.net(x[..., jnp.array(self.active_dims)])
        if self.transform is not None:
            out = self.inv_transform(out)
        return out

    def fit(
        self,
        x_train: Float[np.ndarray, "... Din"],
        y_train: Float[np.ndarray, "... Dout"],
        val_data: tuple[Float[np.ndarray, "... Din"], Float[np.ndarray, "... Dout"]],
        /,
        key: Array,
        opt: ox.GradientTransformation,
        *,
        w_train: Float[np.ndarray, "... Dout"]=None,
        batch_size: int = 2**12,
        n_steps: int = 400,
        verbose: bool = True,
    ) -> tuple["NeuralMeanFunction", dict[str, Array]]:
        """Train the neural mean function."""

        x_train, y_train = map(jnp.asarray, (x_train, y_train))
        val_data = tuple(map(jnp.asarray, val_data))

        train_dl = dataloader(
            x_train,
            y_train,
            batch_size=batch_size,
            key=key,
            w=w_train,
            shuffle=True,
        )

        moduledef, params = nnx.split(self)

        def train_step(params, opt_state, batch):
            x, y, w = batch
            y = y[..., 0]
            w = w[...,0] if w is not None else 1.0

            def loss_fn(params):
                y_pred = nnx.merge(moduledef, params)(x)
                loss = wt_loss(y, y_pred[...,0], w)
                return jnp.mean(loss)

            value, grads = jax.value_and_grad(loss_fn)(params)
            updates, opt_state = opt.update(grads, opt_state, params)
            params = ox.apply_updates(params, updates)
            return params, opt_state, value
        
        def val_step(params, data):
            x, y = data
            y_pred = nnx.merge(moduledef, params)(x)
            log = {}
            log["val_loss"] = wt_loss(y[...,0], y_pred[...,0])
            log["val_mse"] = jnp.mean(jnp.square(y_pred[...,0] - y[...,0]))
            log["val_mae"] = jnp.mean(jnp.abs(y_pred[...,0] - y[...,0]))
            log["val_p99.9"] = jnp.percentile(y_pred[...,0], 99.9)
            return log
        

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


class ConstantMeanFunction(AbstractMeanFunction):
    def __init__(self, constant=None) -> None:
        self.constant = _init_check_params(constant, Param)

    def __call__(self, x: Float[Array, "... Din"]) -> Float[Array, "... 1"]:
        return jnp.ones((*x.shape[:-1], 1)) * self.constant


class LambdaMeanFunction(AbstractMeanFunction):
    def __init__(self, active_dims: list[int], fn: tp.Callable) -> None:
        self.active_dim = active_dims
        self.fn = fn

    def __call__(self, x: Float[Array, "... Din"]) -> Float[Array, "... 1"]:
        return self.fn(x[..., jnp.array(self.active_dim)])


EPSILON = 5.0
TAU = 0.4

@jax.jit
def wt_loss(vel, hat_vel, w=1.0):
    beta_i = (EPSILON + vel) / (EPSILON + hat_vel)
    tau_i = jnp.where(hat_vel >= vel, TAU, 1 - TAU)
    squared_diff = (hat_vel - beta_i * vel)**2
    L = jnp.mean(tau_i * squared_diff * w)
    return L

@jax.jit
def mse(vel, hat_vel):
    return jnp.mean(jnp.square(vel - hat_vel))

def dataloader(x, y, batch_size, *, key, w=None, shuffle=True):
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
            if w is not None:
                yield jnp.array(x[batch_perm]), jnp.array(y[batch_perm]), jnp.array(w[batch_perm])
            else:
                yield jnp.array(x[batch_perm]), jnp.array(y[batch_perm]), None
            start = end
            end = start + batch_size

__all__ = [
    "AbstractMeanFunction",
    "NeuralMeanFunction",
    "ConstantMeanFunction",
    "LambdaMeanFunction",
]
