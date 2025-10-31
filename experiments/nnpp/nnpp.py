import argparse
from pathlib import Path

import jax
import jax.random as jr
import jax.numpy as jnp
import xarray as xr
import dill as pickle
import matplotlib.pyplot as plt
import numpy as np
import optax as ox

from swagp.data.preproc import Partitioner, Standardizer
from swagp.data.dataset import Dataset
import swagp.nn as nn
from swagp.nn.nnpp import NeuralPostProcessing


NNPP_INPUTS = [
    "weather:wind_speed_of_gust",
    "weather:wind_speed_of_gust_p1h",
    "weather:wind_speed_of_gust_m1h",
    "weather:wind_speed_of_gust_3h_diff",
    "weather:sx_500m",
    "time:sin_hourofday",
    "time:cos_hourofday",
    "static:elevation",
    "static:tpi_500m",
    "static:tpi_2000m",
    "static:model_elevation_difference",
    "static:we_derivative_2000m",
    "static:sn_derivative_2000m",
]

INPUTS = sorted(NNPP_INPUTS)

A, B = 4.75, 0.56

key = jr.PRNGKey(123)

def inv_transform_fn(x: jax.Array) -> jax.Array:
    return A * jnp.exp(B * x)

def transform_fn(y: jax.Array) -> jax.Array:
    return (jnp.log(y + 1e-4) - jnp.log(A)) / B


def main(args: argparse.Namespace):

    args.inputs = NNPP_INPUTS


    # -------------------------------------------------------------------------
    # Load and preprocess the data
    # -------------------------------------------------------------------------

    x = xr.open_zarr(args.data / "x.zarr").isel(time=slice(1, -1))[INPUTS]
    y = xr.open_zarr(args.data / "y.zarr").isel(time=slice(1, -1))[[args.target]]
    partitioner = Partitioner(y[args.target], seed=args.seed)
    partitioner.pickle(args.out)
    train = partitioner.get(x, y, p="train")
    val_target = partitioner.get(x, y, p="val_target")

    train = Dataset.from_xarray(*train)
    val_target = Dataset.from_xarray(*val_target)

    standardizer = Standardizer.fit(train.x, axis=(0, 1))
    for s in train, val_target:
        s.x = standardizer.transform(s.x)

    standardizer.pickle(args.out)


    xt = train.x.reshape(-1, len(INPUTS))
    yt = train.y.reshape(-1, 1)
    x_val = val_target.x.reshape(-1, len(INPUTS))
    y_val = val_target.y.reshape(-1, 1)
    t_mask = ~np.isnan(xt).any(-1) & ~np.isnan(yt).any(-1)
    v_mask = ~np.isnan(x_val).any(-1) & ~np.isnan(y_val).any(-1)
    xt = xt[t_mask]
    yt = yt[t_mask]
    x_val = x_val[v_mask]
    y_val = y_val[v_mask]

    yt, y_val = transform_fn(yt), transform_fn(y_val)
    
    # -------------------------------------------------------------------------
    # Define the model and train it
    # -------------------------------------------------------------------------

    model = NeuralPostProcessing(
        net=nn.MLP(len(NNPP_INPUTS), [64, 64], 2, key=key),
    )



    fit_kwargs = {
        "batch_size": args.batch_size,
        "n_steps": args.max_steps,
        "verbose": True,
        "lr": args.lr,
    }


    opt = ox.adabelief(fit_kwargs.pop("lr"))
    model, history = model.fit(
        xt,
        yt,
        (x_val, y_val),
        key=jr.key(args.seed),
        opt=opt,
        **fit_kwargs,
    )


    # -------------------------------------------------------------------------
    # Save the model and training history
    # -------------------------------------------------------------------------

    with open(args.out / "trained_model.pkl", "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)

    fig, ax = plt.subplots(layout="constrained")
    ax.plot(np.array(history["val_loss"])[50:], c="r")
    ax.set_ylabel("Validation CRPS", color="r")
    ax2 = ax.twinx()
    ax2.plot(np.array(history["loss"])[50:], c="b")
    ax2.set_ylabel("Training CRPS", color="b")
    ax.set_xlabel("Training step")
    plt.savefig(args.out / "history.png")


    # -------------------------------------------------------------------------
    # Save run configuration
    # -------------------------------------------------------------------------

    with open(args.out / "config.pkl", "wb") as f:
        args.inputs = INPUTS
        args.target = args.target
        pickle.dump(args, f, protocol=pickle.HIGHEST_PROTOCOL)

    
    print("Done! 🎉")


if __name__ == "__main__":

    # default relative paths
    file = Path(__file__)
    filename = file.name[:-3]
    out_dir = (file.parent / "output") / filename
    data_dir = file.parents[2] / "data"

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=data_dir, type=Path)
    parser.add_argument("--out", default=out_dir, type=Path)
    parser.add_argument("--experiment", default=filename)
    parser.add_argument("--target", default="weather:wind_speed_of_gust")
    parser.add_argument("--batch_size", default=2**16, type=int)
    parser.add_argument("--max_steps", default=1000, type=int)
    parser.add_argument("--lr", default=0.0007, type=float)
    parser.add_argument("--seed", default=123, type=int)
    parser.add_argument("-v", "--verbose", default=True)
    args = parser.parse_args()
    
    main(args)
