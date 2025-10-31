from pathlib import Path

import dill as pickle
import jax.random as jr
import matplotlib.pyplot as plt
import numpy as np
import optax as ox
import xarray as xr

import swagp.gp as gp
from swagp.data.dataset import Dataset
from swagp.data.preproc import (
    NormalTransformer,
    Partitioner,
    QuantileTransformer,
    Standardizer,
)
from swagp.evaluation import evaluate
from swagp.models import GaussianProcessesModel, NeuralPostprocessingModel


def gp_model_meta_training_data(
    data_dir: Path,
    out_dir: Path,
    inputs: str,
    target: str,
    transform: str | None = "quantile",
    seed: int = 123,
) -> tuple[Dataset,...]:

    # open data
    x = xr.open_zarr(data_dir / "x.zarr").isel(time=slice(1, -1))[inputs]
    y = xr.open_zarr(data_dir / "y.zarr").isel(time=slice(1, -1))[[target]]

    # this needs special care
    nwp_input_idx = inputs.index("weather:wind_speed_of_gust")

    # preprocessing: partition, standardize & (optionally) transform
    partitioner = Partitioner(y[target], seed=seed)
    partitioner.pickle(out_dir / "artifacts")
    data = {p: partitioner.get(x, y, p=p) for p in ["train", "val_context", "val_target"]}

    train = Dataset.from_xarray(*data["train"])
    val_context = Dataset.from_xarray(*data["val_context"])
    val_target = Dataset.from_xarray(*data["val_target"])

    # transform target to normal distribution
    if transform == "quantile":
        transformer = QuantileTransformer.fit(train.y, axis=(0, 1))
    elif transform == "normal":
        transformer = NormalTransformer.fit(train.y, axis=(0, 1))
    elif transform is None:
        pass
    else:
        raise ValueError(f"Unknown transform: {transform}")

    if transform is not None:        
        transformer.pickle(out_dir / "artifacts")
        for s in train, val_context, val_target:
            s.y = transformer.transform(s.y)
            # s.x[..., [nwp_input_idx]] = transformer.transform(s.x[...,[nwp_input_idx]])
    
    # standardize inputs
    standardizer = Standardizer.fit(train.x, axis=(0, 1))

    # no additional standardization for the NWP input as it is already transformed
    # standardizer.scale[nwp_input_idx] = 1.0
    # standardizer.loc[nwp_input_idx] = 0.0

    for s in train, val_context, val_target:
        s.x = standardizer.transform(s.x)

    standardizer.pickle(out_dir / "artifacts")

    return train, val_context, val_target

def gp_model_meta_training(
    data_dir: Path,
    out_dir: Path,
    model: GaussianProcessesModel,
    inputs: list[str],
    target: str = "weather:wind_speed_of_gust",
    transform: str | None = "quantile",
    seed: int = 123,
    fit_kwargs: dict = {},
):
    key = jr.PRNGKey(seed)

    out_dir.mkdir(parents=True, exist_ok=True)

    train, val_context, val_target = gp_model_meta_training_data(
        data_dir, out_dir, inputs, target, transform, seed=seed
    )

    # opt = ox.adabelief(fit_kwargs.pop("lr"))
    # opt = ox.adam(fit_kwargs.pop("lr"))
    opt = ox.adam(fit_kwargs.pop("lr"))
    model, history = model.meta_fit(
        train,
        val_context,
        val_target,
        key=key,
        opt=ox.multi_transform(
            {
                "nonneg": ox.chain(opt, gp.constrain_params()),
                "nn": opt,
                "others": opt,
            },
            gp.label_params,
        ),
        **fit_kwargs,
    )

    with open((out_dir / "artifacts") / "trained_model.pkl", "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)

    fig, ax = plt.subplots(layout="constrained")
    ax.plot(np.array(history["val_nmll"])[50:], c="r")
    ax.set_ylabel("Validation NMLL", color="r")
    ax2 = ax.twinx()
    ax2.plot(np.array(history["nmll"])[50:], c="b")
    ax2.set_ylabel("Training NMLL", color="b")
    ax.set_xlabel("Training step")
    plt.savefig(out_dir / "history.png")

    

    return model



def nn_model_training(
    data_dir: Path,
    out_dir: Path,
    model: NeuralPostprocessingModel,
    inputs: list[str],
    target: str = "weather:wind_speed_of_gust",
    quantile_transform: bool = True,
    seed: int = 123,
    fit_kwargs: dict = {},
):
    key = jr.PRNGKey(seed)

    out_dir.mkdir(parents=True, exist_ok=True)

    # open data
    x = xr.open_zarr(data_dir / "x.zarr").isel(time=slice(1, -1))
    baseline = x["weather:wind_speed_of_gust"].isel(time=slice(1, -1))
    y = xr.open_zarr(data_dir / "y.zarr").isel(time=slice(1, -1))[[target]]
    x = x[inputs]

    # partition data and standardize
    partitioner = Partitioner(y[target], seed=seed)
    partitioner.pickle(out_dir / "artifacts")
    data = {p: partitioner.get(x, y, p=p) for p in ["train", "val_target", "test_target"]}

    standardizer = Standardizer.fit(data["train"][0], dims=("time","station"))
    for k, v in data.items():
        data[k][0] = standardizer.transform(v[0])
    standardizer.pickle(out_dir / "artifacts")

    train = Dataset.from_xarray(*data["train"])
    val_target = Dataset.from_xarray(*data["val_target"])

    # quantile transformation
    if quantile_transform:
        qt = QuantileTransformer.fit(train.y, axis=(0, 1))
        qt.pickle(out_dir / "artifacts")
        for s in [train, val_target]:
            s.y = qt.transform(s.y)

    # train model
    opt = ox.adabelief(fit_kwargs.pop("lr"))
    model, history = model.fit(
        train.x.reshape(-1, len(inputs)),
        train.y.reshape(-1, 1),
        (val_target.x.reshape(-1, len(inputs)), val_target.y.reshape(-1,1)),
        key=key,
        opt=opt,
        **fit_kwargs,
    )

    with open((out_dir / "artifacts") / "trained_model.pkl", "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)

    fig, ax = plt.subplots(layout="constrained")
    ax.plot(np.array(history["val_crps"][200:]), c="r")
    ax.set_ylabel("Validation CRPS", color="r")
    ax2 = ax.twinx()
    ax2.plot(np.array(history["crps"][200:]), c="b")
    ax2.set_ylabel("Training CRPS", color="b")
    ax.set_xlabel("Training step")
    plt.savefig(out_dir / "history.png")


    # evaluate (test set)
    test_target = Dataset.from_xarray(*data["test_target"])
    obs = test_target._y_xarray[target]
    dist = model.marginal_dist(test_target.x.reshape(-1, len(inputs)))
    samples = model.sample(test_target.x.reshape(-1, len(inputs)), key, 101)
    if quantile_transform:
        samples = qt.inverse_transform(samples)
    pred = test_target.wrap_pred(samples.reshape(*test_target.y.shape[:-1], 101))
    evaluate(pred, obs, out_dir, baselines={"COSMO-1E control": baseline})
    return model