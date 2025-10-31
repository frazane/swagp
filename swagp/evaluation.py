import functools as ft
from pathlib import Path

import dill as pickle
import jax
import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

import swagp.gp as gp
from swagp.data.dataset import Dataset
from swagp.data.extract import get_case_study
from swagp.data.preproc import (
    NormalTransformer,
    Partitioner,
    QuantileTransformer,
    Standardizer,
)
from swagp.models import GaussianProcessesModel, NeuralPostprocessingModel
from swagp.plotting import (
    animate_field,
    meteogram_station_timerange,
    meteograms,
    pit_histogram,
    reliability_diagram,
)

jax.config.update("jax_enable_x64", True)


def gp_model_evaluate(
    data_dir: Path,
    exp_dir: Path,
    inputs: list[str],
    target: str = "weather:wind_speed_of_gust",
    transform: str | None = "quantile",
    seed: int = 123,
    n_basis_fns: int | None = 2000,
    n_samples: int = 101,
    eval_tag: str | None = None,
):
    key = jr.PRNGKey(seed)
    print(n_basis_fns)

    # open and preprocess data
    x = xr.open_zarr(data_dir / "x.zarr").isel(time=slice(1, -1))
    y = xr.open_zarr(data_dir / "y.zarr").isel(time=slice(1, -1))[[target]]
    baseline = x["weather:wind_speed_of_gust"].isel(time=slice(1, -1))
    x = x[inputs]
    
    partitioner = Partitioner.from_pickle(exp_dir / "artifacts")
    standardizer = Standardizer.from_pickle(exp_dir / "artifacts")
    if transform == "quantile":
        transformer = QuantileTransformer.from_pickle(exp_dir / "artifacts")
    elif transform == "normal":
        transformer = NormalTransformer.from_pickle(exp_dir / "artifacts")
    else:
        transform = False

    test_context = partitioner.get(x, y, p="test_context")
    test_target = partitioner.get(x, y, p="test_target")

    test_context[0] = standardizer.transform(test_context[0])
    test_target[0] = standardizer.transform(test_target[0])

    test_context = Dataset.from_xarray(*test_context)
    test_target = Dataset.from_xarray(*test_target)

    if transform:
        test_context.y = transformer.transform(test_context.y)

    obs = test_target._y_xarray[target]

    # get trained model
    with open((exp_dir / "artifacts") / "trained_model.pkl", "rb") as f:
        model: GaussianProcessesModel = pickle.load(f)

    # if tagged evaluation, update output dir
    if eval_tag is not None:
        exp_dir = exp_dir / eval_tag

    ###################################################################################
    # evaluate posterior on target stations using context stations
    ###################################################################################

    if n_basis_fns is None:

        @jax.jit
        def sampling_fn(xt, xc, yc, ycm, *, key):
            # if model.likelihood is not None:
                # yc = model.likelihood(xc.reshape(-1, xc.shape[-1])).bijector.inverse(yc.reshape(-1)).reshape(yc.shape)
            mu, var = jax.vmap(model.marginal)(xt, xc, yc, ycm)
            out = gp.Normal(mu, jnp.sqrt(var)).sample(key[0], (101,))
            # if model.likelihood is not None:
                # bj = model.likelihood(xt.reshape(-1, xt.shape[-1])).bijector
                # out = jax.vmap(bj.forward)(out.reshape(101, -1)).reshape(out.shape)
            return out

    else:

        @jax.vmap
        @jax.jit
        def sampling_fn(xt, xc, yc, ycm, *, key):
            fn, _ = model.functional_sample(
                xc, yc, key, n_samples=n_samples, n_basis_fns=n_basis_fns, yc_mask=ycm
            )
            return fn(xt).T

    batches = range(0, 256 * (test_target.x.shape[0] // 256 + 2), 256)
    samples = []
    for b, e in zip(batches[:-1], batches[1:]):
        key, _ = jr.split(key)
        batch = (
            test_target.x[b:e],
            test_context.x[b:e],
            test_context.y[b:e],
            test_context.mask[b:e],
        )
        samples.append(
            sampling_fn(*map(jnp.asarray, batch), key=jr.split(key, batch[0].shape[0]))
        )
    samples = jnp.concatenate(samples)

    if transform:
        samples = transformer.inverse_transform(samples)

    pred = test_target.wrap_pred(samples, name=target)
    evaluate(pred, obs, exp_dir, baselines={"COSMO-1E control": baseline})

    ###################################################################################
    # evaluate posterior on target stations using target stations ("local" / "gauged")
    ###################################################################################

    if n_basis_fns is None:

        @jax.jit
        def sampling_fn(xt, xc, yc, ycm, *, key):
            mu, var = jax.vmap(model.marginal)(xt, xc, yc, ycm)
            return gp.Normal(mu, jnp.sqrt(var)).sample(key[0], (n_samples,))

    else:

        @jax.vmap
        @jax.jit
        def sampling_fn(xt, xc, yc, ycm, *, key):
            fn, _ = model.functional_sample(
                xc, yc, key, n_samples=n_samples, n_basis_fns=n_basis_fns, yc_mask=ycm
            )
            return fn(xt).T

    batches = range(0, 256 * (test_target.x.shape[0] // 256 + 2), 256)
    samples = []
    for b, e in zip(batches[:-1], batches[1:]):
        key, _ = jr.split(key)
        batch = (
            test_target.x[b:e],
            test_target.x[b:e],
            (
                transformer.transform(test_target.y[b:e])
                if transform
                else test_target.y[b:e]
            ),
            test_target.mask[b:e],
        )
        samples.append(
            sampling_fn(*map(jnp.asarray, batch), key=jr.split(key, batch[0].shape[0]))
        )
    samples = jnp.concatenate(samples)

    if transform:
        samples = transformer.inverse_transform(samples)

    pred = test_target.wrap_pred(samples, name=target)
    evaluate(pred, obs, exp_dir / "hyperlocal", baselines={"COSMO-1E control": baseline})

    ###################################################################################
    # evaluate prior on target stations
    ###################################################################################

    if n_basis_fns is None:

        @jax.jit
        def sampling_fn(xt, *, key):
            mu, var = jax.vmap(model.prior.marginal_dist)(xt)
            out =  gp.Normal(mu, jnp.sqrt(var)).sample(key[0], (n_samples,))
            return out

    else:

        @jax.vmap
        @jax.jit
        def sampling_fn(xt, *, key):
            fn, _ = model.prior.functional_sample(
                key, n_samples=n_samples, n_basis_fns=n_basis_fns
            )
            return fn(xt).T

    batches = range(0, 256 * (test_target.x.shape[0] // 256 + 2), 256)
    samples = []
    for b, e in zip(batches[:-1], batches[1:]):
        key, _ = jr.split(key)
        batch = test_target.x[b:e]
        samples.append(sampling_fn(batch, key=jr.split(key, batch.shape[0])))
    samples = jnp.concatenate(samples)

    if transform:
        samples = transformer.inverse_transform(samples)

    pred = test_target.wrap_pred(samples, name=target)
    evaluate(pred, obs, exp_dir / "prior", baselines={"COSMO-1E control": baseline})


def evaluate(pred: xr.DataArray, obs: xr.DataArray,out_dir: Path,  baselines=None, do_meteograms=True):
    """Compute evaluation metrics and plots."""
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axs = plt.subplots(1, 3, figsize=(9, 4), sharey=True, layout="constrained")
    for i, t in enumerate([10, 20, 30]):
        axs[i] = reliability_diagram(pred.values, obs.values, t, axs[i], annotate=False)
        axs[i].set(xlabel="Forecast probability")
        axs[i].set_title(f"Threshold = {t} " r"$ms^{-1}$", fontdict={"fontsize": 8})
    axs[0].set(ylabel="Observed relative frequency")
    fig.savefig(out_dir / "reliability_diagram.png")

    plt.clf()
    fig, axs = plt.subplots(1, 3, figsize=(9, 4), sharey=True, layout="constrained")
    for i, t in enumerate([None, 2, 4]):
        axs[i] = pit_histogram(pred.values, obs.values, axs[i], bins=51, threshold=t)
        axs[i].set(xlabel="PIT value")
        axs[i].set_ylim(0, 1.8)
        if t:
            axs[i].set_title(f"Threshold = {t} " r"$ms^{-1}$", fontdict={"fontsize": 9})
    axs[0].set(ylabel="Relative frequency")
    fig.savefig(out_dir / "pit_histogram_crps.png")

    plt.clf()
    meteograms(
        pred,
        obs,
        stations=obs["station"].values,
        out_dir=out_dir / "meteograms",
        seed=123,
        baselines=baselines,
    )


def gp_model_case_study(
    data_dir: Path,
    exp_dir: Path,
    inputs: list[str],
    target: str = "weather:wind_speed_of_gust",
    case_studies: list[dict] = [{"event": "mathis_20230331", "region": "switzerland"}],
    transform: str | None = "quantile",
    n_realizations: int = 51,
    n_basis_fns: int | None = 2000,
    seed: int = 123,
    animation=False,
):
    """Compute some case studies, as defined by the time range and spatial extent."""

    key = jr.PRNGKey(seed)

    standardizer = Standardizer.from_pickle(exp_dir / "artifacts")
    if transform == "quantile":
        transformer = QuantileTransformer.from_pickle(exp_dir / "artifacts")
    elif transform == "normal":
        transformer = NormalTransformer.from_pickle(exp_dir / "artifacts")
    else:
        transform = False

    for cs in case_studies:
        out_dir = exp_dir / "case_studies" / f"{cs['event']}_{cs['region']}"
        out_dir.mkdir(parents=True, exist_ok=True)

        x_grid, x, y = get_case_study(
            data_dir,
            **cs,
            coarsen_topo=5,
            grid_resolution=250.0,
        )
        baseline = x["weather:wind_speed_of_gust"].isel(time=slice(1, -1))
        x_grid, x, y = x_grid[inputs], x[inputs], y[[target]]
        x_grid = standardizer.transform(x_grid)
        x = standardizer.transform(x)

        tslice = slice(1, -1)
        grid = Dataset.from_xarray(x_grid.isel(time=tslice))
        context = Dataset.from_xarray(x.isel(time=tslice), y.isel(time=tslice))
        if transform:
            context.y = transformer.transform(context.y)

        # get trained model
        with open((exp_dir / "artifacts") / "trained_model.pkl", "rb") as f:
            model: GaussianProcessesModel = pickle.load(f)

        bw = None
        samples = []
        for i, (xt, xc, yc, ycm) in enumerate(
            zip(grid.x, context.x, context.y, context.mask)
        ):
            print(f"Timestep: {i}")
            key, _ = jr.split(key)
            xt, xc, yc, ycm = jax.device_put((xt, xc, yc, ycm), jax.devices()[0])
            sampling_fn, bw = model.functional_sample(
                xc,
                yc,
                key,
                n_samples=n_realizations,
                n_basis_fns=n_basis_fns,
                yc_mask=ycm,
                ar_basis_weights=bw,
                ar_coef=0.8,
            )
            bs = 2**16
            batches = range(0, bs * (xt.shape[0] // bs + 2), bs)
            batches = zip(batches[:-1], batches[1:])
            out = np.concatenate(
                [np.asarray(sampling_fn(xt[b:e])) for b, e in batches], -1
            )

            samples.append(
                transformer.inverse_transform(out.T) if transform else out.T
            )
        samples = grid.wrap_pred(np.stack(samples), name=target)
        cmap = "viridis"
        norm = plt.Normalize(0, 50)

        if animation:
            for i in range(n_realizations):
                animate_field(
                    samples[..., i],
                    filename=f"member_{i:02}.gif",
                    out_dir=out_dir,
                    cmap=cmap,
                    norm=norm,
                )

        fig, ax = plt.subplots()
        samples_max = samples.max("time")
        samples_max.mean("realization").plot.imshow(ax=ax)
        plt.savefig(out_dir / "max_mean.png")

        fig, ax = plt.subplots()
        samples_max.std("realization").plot.imshow(ax=ax)
        plt.savefig(out_dir / "max_std.png")


        ###################################################################################
        # evaluate posterior on target stations using target stations ("local" / "gauged")
        ###################################################################################


        # select stations in the case study region
        region_slice = {
            "x": slice(x_grid["x"].min().values, x_grid["x"].max().values),
            "y": slice(x_grid["y"].min().values, x_grid["y"].max().values),
        }
        y = y.reset_index("station").set_xindex(["x"]).sortby("x").sel(x=region_slice["x"])
        y = y.reset_index("x").set_xindex(["y"]).sortby("y").sel(y=region_slice["y"])
        y = y.reset_index("y").set_xindex("station")
        y = y.isel(time=slice(1, -1))


        if n_basis_fns is None:
            @jax.jit
            def sampling_fn(xt, xc, yc, ycm, *, key):
                mu, var = jax.vmap(model.marginal)(xt, xc, yc, ycm)
                return gp.Normal(mu, jnp.sqrt(var)).sample(key[0], (n_realizations * 2,))

        else:
            
            @jax.vmap
            @jax.jit
            def sampling_fn(xt, xc, yc, ycm, *, key):
                fn, _ = model.functional_sample(
                    xc,
                    yc,
                    key,
                    n_samples=n_realizations * 2,
                    n_basis_fns=n_basis_fns,
                    yc_mask=ycm,
                )
                return fn(xt).T

        print(context.x.shape)
        print(context.y.shape)
        samples = sampling_fn(context.x, context.x, context.y, context.mask, key=jr.split(key, context.x.shape[0]))


        if transform:
            samples = transformer.inverse_transform(samples)

        pred = context.wrap_pred(samples, name=target).reindex_like(y)
        obs = y[target].reindex_like(pred)
        (out_dir / "meteograms").mkdir(parents=True, exist_ok=True)

        for station in obs["station"].values:
            fig, ax = plt.subplots()
            ax = meteogram_station_timerange(
                pred.sel(station=station),
                obs.sel(station=station),
                ax = ax,
                draw_labels=True,
                baselines={"CO1E": baseline.sel(station=station)},
            )
            plt.legend()
            plt.savefig((out_dir / "meteograms") / f"{station}.png")
            plt.cla()
            plt.clf()