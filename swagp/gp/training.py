import functools as ft
import typing as tp

import jax
import jax.numpy as jnp
import jax.random as jr
import optax as ox
from tqdm.auto import tqdm
from flax import nnx
from jaxtyping import Array, Float
import scoringrules as sr

import swagp.gp as gp
from swagp.data.dataset import Dataset

sr.register_backend("jax")

class TrainingMixin(nnx.Module):
    """ Train a Gaussian Processes model.
    
    These methods assume that the training dataset consists in x and y pairs
    of shape (N, D) and (N, 1) respectively, where N is the number of data points
    and D is the dimensionality of the input.
    """
    def fit(
        self,
        train: Dataset,
        /,
        key: Array,
        opt: ox.GradientTransformation,
        *,
        batch_size: int = -1,
        n_steps: int = 400,
        verbose: bool = True,
    ) -> tuple[tp.Self, dict[str, Array]]:
        dev = jax.devices()[0]
        train = jax.device_put(train, dev).astype("float32")

        if batch_size != -1:
            train_dl = dataloader(
                train.x,
                train.y.at[~train.mask].set(0.),
                batch_size=batch_size,
                key=key,
                y_mask=train.mask,
                shuffle=True,
            )

        params, static, graphdef = self.split(gp.Not(gp.Static), gp.Static)
        train_state = nnx.TrainState(
            graphdef,
            params=params,
            tx=opt,
            static=static,
        )

        iter_keys = jr.split(key, n_steps)

        pbar = tqdm(iter_keys, desc="Training") if verbose else iter_keys
        history = []
        for step, key in enumerate(pbar):
            key, _ = jr.split(key)
            batch = next(train_dl) if batch_size != -1 else (train.x, train.y, train.mask)
            train_state, train_loss = self.train_step(train_state, batch)
            log = {"nmll": round(train_loss, 3)}
            pbar.set_postfix({k: f"{v:.3f}" for k, v in log.items()})
            history.append(log)
        
        history = jax.tree_map(lambda *xs: list(xs), *history)
        history = jax.tree_util.tree_map(
            lambda x: jnp.asarray(x), history, is_leaf=lambda x: isinstance(x, list)
            )
        model = graphdef.merge(train_state.params, static)
        train = jax.device_get(train)
        return model, history

    @ft.partial(jax.jit, static_argnums=0)
    def train_step(self, state: nnx.TrainState, batch):
        x, y, mask = batch

        def loss_fn(params):
            apply_caller = state.apply(params, "static")
            return apply_caller.nmll(x, y, mask)[0]

        loss, grads = jax.value_and_grad(loss_fn)(state.params)
        state = state.apply_gradients(grads=grads)
        return state, loss
    

class MetaTrainingMixin(nnx.Module):
    """ Meta-train a Gaussian Processes model on batches of datasets.
    
    These methods assume that meta-training dataset consists of T tasks where each
    task is a dataset with x and y pairs of shape (N, D) and (N, 1) respectively, 
    where N is the number of data points and D is the dimensionality of the input.
    The meta-dataset is therefore with x of shape (T, N, D) and y (T, N, 1).
    The goal of the meta-training is to optimize the parameters of the model across all
    tasks in the meta-dataset.

    """
    def meta_fit(
        self: tp.Self,
        train: Dataset,
        val_context: Dataset,
        val_target: Dataset,
        /,
        key: Array,
        opt: ox.GradientTransformation,
        *,
        batch_size: int = 32,
        n_steps: int = 400,
        verbose: bool = True,
        static_paths = [],
    ) -> tuple[tp.Self, dict[str, Array]]:
        dev = jax.devices()[0]

        train.y[train.mask] = 1e-3
        val_context.y[val_context.mask] = 1e-3
        val_target.y[val_target.mask] = 1e-3


        train = jax.device_put(train, dev).astype("float32")
        val_context = jax.device_put(val_context, dev).astype("float32")
        val_target = jax.device_put(val_target, dev).astype("float32")

        train_dl = dataloader(
            train.x,
            train.y,
            batch_size=batch_size,
            key=key,
            y_mask=train.mask,
            shuffle=True,
        )
        val_dl = taskloader(val_context, val_target, batch_size=256, key=key)

        static_filter = gp.Any(gp.Static, gp.filter_paths(static_paths))
        graphdef, params, static = nnx.split(self, gp.Not(static_filter), static_filter)
        print("Trained parameters:", ["/".join(map(str, k)) for k in params.flat_state().keys()])
        print("Frozen parameters:", ["/".join(map(str, k)) for k in static.flat_state().keys()])

        
        def meta_train_step(params, opt_state, batch):
            x, y, mask = batch
            def loss_fn(params):
                model = nnx.merge(graphdef, params, static)
                return jnp.mean(jax.vmap(model.nmll)(x, y, mask))
            loss, grads = jax.value_and_grad(loss_fn)(params)
            updates, opt_state = opt.update(grads, opt_state, params)
            params = ox.apply_updates(params, updates)
            return params, opt_state, loss


        def meta_val_step(params, batch):
            @jax.vmap
            def val_loss_fn(xc, yc, yc_mask, xq, yq, yq_mask):
                model: gp.Posterior = nnx.merge(graphdef, params, static)
                yq = jnp.squeeze(yq)
                obs_var = model.likelihood.obs_noise_var(yq)
                yq = model.likelihood.transform(yq)
                mu, var = model.marginal(xq, xc, yc, yc_mask)
                out = sr.crps_normal(yq, mu, jnp.sqrt(var + obs_var), backend="jax")
                return out
            crps = jnp.mean(val_loss_fn(*batch), where=~batch[5][...,0])
            return {"val_crps": round(crps, 3)}
    

        iter_keys = jr.split(key, n_steps)

        history = []
        pbar = tqdm(iter_keys, desc="Training") if verbose else iter_keys
        opt_state = opt.init(params)
        for key in pbar:
            key, _ = jr.split(key)
            params, opt_state, train_loss = meta_train_step(params, opt_state, next(train_dl))
            val_log = meta_val_step(params, next(val_dl))
            val_log["nmll"] = round(train_loss, 3)
            pbar.set_postfix({k: f"{v:.3f}" for k, v in val_log.items()})
            history.append(val_log)

        history = jax.tree_map(lambda *xs: list(xs), *history)
        history = jax.tree_util.tree_map(
            lambda x: jnp.asarray(x), history, is_leaf=lambda x: isinstance(x, list)
            )
        model = nnx.merge(graphdef, params, static)

        train = jax.device_get(train)
        val_context = jax.device_get(val_context)
        val_target = jax.device_get(val_target)

        return model, history



# at each step we sample a subset of stations, so we don't always use
# the same set of stations which could result in coadaptation/overfitting
def _select_random_station_set(key, n_stations):
    return jr.choice(key, jnp.arange(n_stations), (128,), replace=False)

def dataloader(x, y, batch_size, *, key, y_mask=None, shuffle=True):
    n_times, n_stations = x.shape[:2]
    indices = jnp.arange(n_times)
    perm = indices
    while True:
        key, _ = jr.split(key)
        if shuffle:
            perm = jr.permutation(key, indices)
        start = 0
        end = batch_size
        while end < n_times:
            key, _ = jr.split(key)
            batch_perm = perm[start:end]
            stations_idx = jax.vmap(_select_random_station_set, in_axes=(0,None))(jr.split(key, batch_size), n_stations)
            bs = jax.vmap(lambda x_, s_idx: x_[s_idx])
            yield bs(x[batch_perm], stations_idx), bs(y[batch_perm], stations_idx), bs(y_mask[batch_perm], stations_idx)
            start = end
            end = start + batch_size


def taskloader(ctx: Dataset, tgt: Dataset, batch_size, *, key, shuffle=True):
    dataset_size = ctx.x.shape[0]
    xc, yc, ycm, xt, yt, ytm = ctx.x, ctx.y, ctx.mask, tgt.x, tgt.y, tgt.mask
    indices = jnp.arange(dataset_size)
    perm = indices
    while True:
        if shuffle:
            perm = jr.permutation(key, indices)
        (key,) = jr.split(key, 1)
        start = 0
        end = batch_size
        while end < dataset_size:
            bidx = perm[start:end]
            _ycm = ycm[bidx] if ycm is not None else None
            _ytm = ytm[bidx] if ytm is not None else None
            yield xc[bidx], yc[bidx], _ycm, xt[bidx], yt[bidx], _ytm
            start = end
            end = start + batch_size

