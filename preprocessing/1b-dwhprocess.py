import pdb

import pandas as pd
import xarray as xr
from pyproj.transformer import Transformer

if __name__ == "__main__":
    DIR = "/scratch/mch/fzanetta/data/swagp/dwh/"
    params = ["fkl010h1"]

    station_meta = (
        pd.read_csv(DIR + "stations_metadata.csv")
        .rename(columns={"nat_abbr": "station", "station_height": "elevation"})
        .drop(["x_coord", "y_coord", "iso_country_cd", "station_id"], axis=1)
        .set_index("station")
    )

    installation_meta = xr.concat(
        [
            pd.read_csv(DIR + f"{p}_metadata.csv")[
                ["height_on_roof", "height_ag", "nat_abbr"]
            ]
            .rename(
                columns={
                    "height_on_roof": "roof_height",
                    "height_ag": "pole_height",
                    "nat_abbr": "station",
                }
            )
            .drop_duplicates()
            .set_index("station")
            .to_xarray()
            .expand_dims(parameter=[p])
            for p in params
        ],
        dim="parameter",
    ).mean("parameter")

    ds = (
        pd.read_parquet(DIR + "dataset", engine="pyarrow")
        .rename(columns={"datetime": "time", "nat_abbr": "station"})
        .assign(time=lambda x: pd.to_datetime(x["time"]))
        .set_index(["time", "station"])
        .to_xarray()
        .assign_coords(station_meta.to_xarray())
        .assign_coords(installation_meta)
    )
    trsf = Transformer.from_crs("EPSG:4326", "EPSG:2056", always_xy=True)
    e, n = map(
        lambda x: xr.Variable("station", x),
        trsf.transform(ds["longitude"], ds["latitude"]),
    )
    ds = ds.assign_coords(x=e, y=n)
    ds = ds.set_xindex("x")
    ds = ds.set_xindex("y")

    print(ds)

    import numpy as np
    nans_ratio = ds["fkl010h1"].isnull().sum("time") / ds["time"].size
    worst_coverage_stations = nans_ratio[np.argsort(-nans_ratio.values)][:10]

    print(f"Station with worst nan ratio: {worst_coverage_stations["station"].values}")
    print(f"With nan ratio: {worst_coverage_stations.values}")
    # pdb.set_trace()
    ds.to_zarr(DIR + "data.zarr", mode="w")
