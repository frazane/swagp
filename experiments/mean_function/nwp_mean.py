import argparse
from pathlib import Path

import jax
import jax.random as jr
import jax.numpy as jnp
import optax as ox
import numpy as np
import dill as pickle
import matplotlib.pyplot as plt
import xarray as xr


import swagp.gp as gp
import swagp.nn as nn
from swagp.data import Dataset, Standardizer, Partitioner


jax.config.update("jax_enable_x64", True)


MF_INPUTS = [
    "weather:wind_speed_of_gust",
]

SPATIAL_INPUTS = [
    "static:elevation",
    "static:easting",
    "static:northing",
]

K_INPUTS = [
    "weather:eastward_wind",
    "weather:northward_wind",
    "static:tpi_500m",
    "static:tpi_2000m",
    "static:elevation",
    "static:easting",
    "static:northing",
    "static:we_derivative_2000m",
    "static:sn_derivative_2000m",
    "time:sin_hourofday",
    "time:cos_hourofday",
]


INPUTS = sorted(
    list(set(MF_INPUTS) | set(K_INPUTS) | set(SPATIAL_INPUTS))
)
A, B, C = 4.63, 0.72, 0.064
key = jr.PRNGKey(123)

# def inv_transform_fn(x: jax.Array) -> jax.Array:
#     return A * jnp.exp(B * x)

# def transform_fn(y: jax.Array) -> jax.Array:
#     return (jnp.log(y + 1e-4) - jnp.log(A)) / B

def inv_transform(z):
    return 4.63 / (0.064 + jnp.exp(-0.72 * z))

def transform(y):
    return - jnp.log(4.63 / y - 0.064) / 0.72

def main(args):

    # -------------------------------------------------------------------------
    # Load and preprocess the data
    # -------------------------------------------------------------------------

    print("Loading and preprocessing data...")
    x = xr.open_zarr(data_dir / "x.zarr").isel(time=slice(1, -1))[INPUTS]
    y = xr.open_zarr(data_dir / "y.zarr").isel(time=slice(1, -1))[[args.target]]
    partitioner = Partitioner(y[args.target], seed=args.seed)
    partitioner.pickle(args.out)
    train = partitioner.get(x, y, p="train")
    val_context = partitioner.get(x, y, p="val_context")
    val_target = partitioner.get(x, y, p="val_target")

    train = Dataset.from_xarray(*train)
    val_context = Dataset.from_xarray(*val_context)
    val_target = Dataset.from_xarray(*val_target)
    print("Loaded:")
    print(f"{train=}"); print(f"{val_context=}"); print(f"{val_target=}")

    standardizer = Standardizer.fit(train.x, axis=(0, 1))
    
    # -------------------------------------------------------------------------
    # do not standardize the NWP prediction (it will be transformed)
    # -------------------------------------------------------------------------
    standardizer.loc[INPUTS.index("weather:wind_speed_of_gust")] = 0.0
    standardizer.scale[INPUTS.index("weather:wind_speed_of_gust")] = 1.0

    for s in train, val_context, val_target:
        s.x = standardizer.transform(s.x)

    standardizer.pickle(args.out)

    # -------------------------------------------------------------------------
    # Define the model mean function and optionally pretrain it
    # -------------------------------------------------------------------------

    mean_function = gp.LambdaMeanFunction(
        active_dims=[INPUTS.index(v) for v in MF_INPUTS],
        fn=transform,
    )


    # -------------------------------------------------------------------------
    # Define the rest of the GP regression model
    # -------------------------------------------------------------------------
        
    spatial_kernel = gp.RBF(
        [INPUTS.index(v) for v in SPATIAL_INPUTS],
        variance=gp.NonNegative(1.0),
        lengthscale=gp.Static([0.3, 0.15, 0.15]),
    )

    neural_kernel = gp.NeuralMapKernel(
        net=nn.MLP(len(K_INPUTS), [32, 32], 2, key=key),
        kernel=gp.RBF(2),
        active_dims=[INPUTS.index(v) for v in K_INPUTS],
    )

    kernel = gp.ProductKernel({"spatial": spatial_kernel, "neural": neural_kernel})
    
    likelihood = gp.TransformedGaussianLikelihood(
        obs_noise_std=gp.Static(1.0),
        a=gp.Static(A),
        b=gp.Static(B),
        c=gp.Static(C),
    )

    model = gp.Posterior(
        mean_function, 
        kernel, 
        likelihood,
    )


    # -------------------------------------------------------------------------
    # Train the model
    # -------------------------------------------------------------------------

    fit_kwargs = {
        "batch_size": args.batch_size,
        "n_steps": args.max_steps,
        "verbose": args.verbose,
    }

    opt = ox.adabelief(args.lr)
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
        static_paths=["mean_function"] if args.pretrain_mean else [],
    )

    # -------------------------------------------------------------------------
    # Save the model and training history
    # -------------------------------------------------------------------------

    with open(args.out / "trained_model.pkl", "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)

    fig, ax = plt.subplots(layout="constrained")
    ax.plot(np.array(history["val_nmll"])[50:], c="r")
    ax.set_ylabel("Validation NMLL", color="r")
    ax2 = ax.twinx()
    ax2.plot(np.array(history["nmll"])[50:], c="b")
    ax2.set_ylabel("Training NMLL", color="b")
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
    parser.add_argument("--pretrain_mean", action="store_true")
    parser.add_argument("--batch_size", default=64, type=int)
    parser.add_argument("--max_steps", default=500, type=int)
    parser.add_argument("--lr", default=0.0001, type=float)
    parser.add_argument("--seed", default=123, type=int)
    parser.add_argument("-v", "--verbose", default=True)
    args = parser.parse_args()
    
    main(args)
