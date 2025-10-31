from pathlib import Path
import argparse
import pdg

import xarray as xr
from swagp.data.extract import get_dataset


class Config:
    data_dir: Path


def main(args: Config):
    x, y = get_dataset(args.data_dir, recompute=args.recompute)
    x = x.drop_encoding()
    y = y.drop_encoding()
    pdg.set_trace()

    x.chunk({"time": "128MB", "station": -1}).to_zarr(
        args.data_dir / "x.zarr", mode="w"
    )
    y.chunk({"time": "128MB", "station": -1}).to_zarr(
        args.data_dir / "y.zarr", mode="w"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract training dataset (x and y).",
    )
    parser.add_argument(
        "--data_dir", default="/scratch/mch/fzanetta/data/swagp/", type=Path
    )
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    main(args)

    print(xr.open_zarr(args.data_dir / "x.zarr"))
