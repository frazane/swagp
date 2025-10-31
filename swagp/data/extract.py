from pathlib import Path

import dask
import dask.array as da
import numpy as np
import xarray as xr
from xarray.core.indexing import map_index_queries

from swagp.data.case_study import sel_case_study

NWP_NAME_MAPPING = {
    "U_10M": "eastward_wind",
    "V_10M": "northward_wind",
    "VMAX_10M": "wind_speed_of_gust",
    "HSURF": "elevation",
}

TOPO_NAME_MAPPING = {
    "NORTHING": "northing",
    "EASTING": "easting",
    "DEM": "elevation",
    "TPI_500M": "tpi_500m",
    "TPI_2000M": "tpi_2000m",
    "SX_50M_RADIUS500": "sx_500m",
    "SLOPE_500M_SIGRATIO1": "slope_500m",
    "SLOPE_2000M_SIGRATIO1": "slope_2000m",
    "VALLEY_NORM_2000M_SMTHFACT0.5": "valley_norm_2000m",
    "VALLEY_DIR_2000M_SMTHFACT0.5": "valley_dir_2000m",
    "WE_DERIVATIVE_500M_SIGRATIO1": "we_derivative_500m",
    "WE_DERIVATIVE_2000M_SIGRATIO1": "we_derivative_2000m",
    "SN_DERIVATIVE_500M_SIGRATIO1": "sn_derivative_500m",
    "SN_DERIVATIVE_2000M_SIGRATIO1": "sn_derivative_2000m",
}

OBS_NAME_MAPPING = {
    # "fkl010h0": "wind_speed",
    # "dkl010h0": "wind_from_direction",
    "fkl010h1": "wind_speed_of_gust",
}


def wdir_fn(u, v):
    return (180 + 180 / np.pi * np.arctan2(u, v)) % 360

def sx_fn(wdir, sx):
    def select_index(idx, sx):
        return sx[idx]

    def find_index(wdir):
        ind = da.round(wdir / 5.0)
        ind = da.where(ind == 360 / 5, 0, ind)  # 360 -> 0
        ind = ind.astype("int16")
        return ind

    idx = xr.apply_ufunc(find_index, wdir, dask="allowed")
    sx: xr.DataArray = xr.map_blocks(select_index, idx, args=(sx.compute(),))
    # sx = sx.drop_vars("wind_from_direction")
    return sx


def epoch_fn(time):
    out = time.values.astype("datetime64[10m]").astype(int)
    return xr.DataArray(out, coords=time.coords, name="epoch")


def load_coords(ds: xr.Dataset):
    for c in ds.coords:
        ds[c] = ds[c].compute()
    return ds


def get_x(
    nwp: xr.Dataset,
    topo: xr.Dataset,
    coords: dict[str, xr.DataArray],
    nwp_interp_method: str = "linear",
) -> xr.Dataset:
    """Extract features (NWP + topo + time) dataset."""

    topo_idx = map_index_queries(
        topo[["y", "x"]], coords, method="nearest"
    ).dim_indexers

    def topo_sel(x: xr.DataArray):
        return x.isel(topo_idx).assign_coords(coords)

    def nwp_interp(x: xr.DataArray):
        return x.interp(coords, method=nwp_interp_method)

    x = xr.Dataset()
    x["weather:eastward_wind"] = (u := nwp_interp(nwp["eastward_wind"]))
    x["weather:northward_wind"] = (v := nwp_interp(nwp["northward_wind"]))
    x["weather:wind_speed"] = np.sqrt(u**2 + v**2)
    x["weather:wind_speed_of_gust"] = (ff := nwp_interp(nwp["wind_speed_of_gust"]))
    x["weather:wind_speed_of_gust_m1h"] = (ff_m1h := ff.shift(time=-1))
    x["weather:wind_speed_of_gust_p1h"] = (ff_p1h := ff.shift(time=1))
    x["weather:wind_speed_of_gust_3h_diff"] = abs(ff_p1h - ff_m1h)
    x["weather:wind_from_direction"] = (wdir := wdir_fn(u, v))
    x["weather:sx_500m"] = sx_fn(wdir, topo_sel(topo["sx_500m"]))
    x["static:easting"] = topo_sel(topo["easting"])
    x["static:northing"] = topo_sel(topo["northing"])
    x["static:elevation"] = (h := topo_sel(topo["elevation"]))
    x["static:model_elevation_difference"] = nwp_interp(nwp["elevation"]) - h
    x["static:tpi_500m"] = topo_sel(topo["tpi_500m"])
    x["static:tpi_2000m"] = topo_sel(topo["tpi_2000m"])
    x["static:valley_norm_2000m"] = topo_sel(topo["valley_norm_2000m"])
    x["static:sn_derivative_500m"] = topo_sel(topo["sn_derivative_500m"])
    x["static:sn_derivative_2000m"] = topo_sel(topo["sn_derivative_2000m"])
    x["static:we_derivative_500m"] = topo_sel(topo["we_derivative_500m"])
    x["static:we_derivative_2000m"] = topo_sel(topo["we_derivative_2000m"])
    x["time:epoch"] = epoch_fn(nwp["time"])
    x["time:sin_hourofday"] = np.sin(nwp["time"].dt.hour)
    x["time:cos_hourofday"] = np.cos(nwp["time"].dt.hour)
    x = x.astype(np.float32)
    x.attrs["nwp_point_interpolation_method"] = nwp_interp_method
    x.attrs["model"] = "COSMO-1E"
    x.attrs["extraction"] = Path(__file__).resolve().as_posix()

    x["x"].attrs = nwp["x"].attrs
    x["y"].attrs = nwp["y"].attrs
    return x


def get_y(
    obs: xr.Dataset, nwp: xr.Dataset | None = None, nwp_interp_method: str = "linear"
) -> xr.Dataset:
    """Extract observational dataset."""

    coords = {"x": obs["x"], "y": obs["y"]}

    def nwp_interp(x: xr.DataArray):
        return x.interp(coords, method=nwp_interp_method)

    y = xr.Dataset()
    y = y.assign_coords(obs.coords)
    y["station"] = y["station"].astype(str)
    y["station_name"] = y["station_name"].astype(str)
    obs = obs.reset_coords(drop=True)
    y["weather:wind_speed_of_gust"] = (ff := obs["wind_speed_of_gust"])

    if nwp is not None:
        y["weather:wind_speed_of_gust_error"] = (
            err := nwp_interp(nwp["wind_speed_of_gust"]) - ff
        )
        y["weather:wind_speed_of_gust_corr"] = -err
    y = y.astype(np.float32)
    y.attrs["data"] = "MeteoSwiss DWH"
    y.attrs["extraction"] = Path(__file__).resolve().as_posix()
    return y


def get_raw_data(data_dir: Path | str) -> tuple[xr.Dataset, ...]:
    data_dir = Path(data_dir)

    nwp = xr.open_zarr(data_dir / "nwp.zarr")
    topo = xr.open_zarr(data_dir / "topo.zarr")
    obs = xr.open_zarr(data_dir / "obs.zarr")

    nwp, topo, obs = map(xr.Dataset.drop_encoding, (nwp, topo, obs))
    nwp, topo, obs = map(load_coords, (nwp, topo, obs))
    nwp, obs = xr.align(nwp, obs)
    xlim = (nwp["x"].min().values, nwp["x"].max().values)
    ylim = (nwp["y"].min().values, nwp["y"].max().values)
    mask = (obs["x"] > xlim[0]) & (obs["x"] < xlim[1])
    mask &= (obs["y"] > ylim[0]) & (obs["y"] < ylim[1])
    obs = obs.where(mask, drop=True)

    nwp = nwp.rename(NWP_NAME_MAPPING).reset_coords("elevation").reset_coords(drop=True)
    topo = (
        topo[list(TOPO_NAME_MAPPING.keys())]
        .rename(TOPO_NAME_MAPPING)
        .reset_coords(drop=True)
    )
    obs = obs.rename(OBS_NAME_MAPPING)
    return nwp, topo, obs


def filter_data(y: xr.Dataset):
    # station filtering
    y = y.dropna("station", how="all")
    y = y.drop_sel(station=["WYN", "SLFLAG", "SLFSPN", "SLFSLF"])

    roof = y["roof_height"].compute()
    pole = y["pole_height"].compute()
    roof_and_pole = pole.fillna(10.0) + roof.fillna(0.0)
    y = y.where((roof_and_pole >= 6.0) & (roof_and_pole <= 15.0), drop=True)

    # measurements filtering
    valuemask = y["weather:wind_speed_of_gust"] < 0.2
    valuemask |= (
        y["weather:wind_speed_of_gust"] > 75.0
    )  # 270 km/h, highest ever recorded in switzerland is 268
    coe_error = y["weather:wind_speed_of_gust_error"].compute()
    errmask = (coe_error < -60) | (coe_error > 60)
    mask = (valuemask | errmask).compute()
    y = y.where(~mask, drop=True).compute()
    y = y.dropna("station", how="all")
    return y


def get_dataset(
    data_dir: Path | str,
    coarsen_topo: int | None = None,
    nwp_interp_method: str = "linear",
    recompute: bool = False,
):  
    data_dir = Path(data_dir)
    if (data_dir / "x.zarr").exists() and not recompute:
        print("Reusing existing dataset...")
        x = xr.open_zarr(data_dir / "x.zarr")
        y = xr.open_zarr(data_dir / "y.zarr")
        return x, y

    nwp, topo, obs = get_raw_data(data_dir)

    if coarsen_topo:
        with dask.config.set(**{"array.slicing.split_large_chunks": False}):
            topo = topo.coarsen(x=coarsen_topo, y=coarsen_topo).mean(["y", "x"])

    coords = {"x": obs["x"], "y": obs["y"]}
    x = get_x(nwp, topo, coords, nwp_interp_method=nwp_interp_method).astype(np.float32)
    y = get_y(obs, nwp=nwp, nwp_interp_method=nwp_interp_method).astype(np.float32)
    y = filter_data(y)
    x, y = xr.align(x, y)
    return x, y


def get_case_study(
    data_dir: Path | str,
    event: str,
    region: str,
    coarsen_topo: int | None = None,
    grid_resolution: float = 250.0,
    nwp_interp_method: str = "linear",
) -> tuple[xr.Dataset]:
    out_dir = Path(data_dir) / f"case_studies/{event}_{region}/"
    if out_dir.exists():
        print(f"{event}_{region} was already computed. Using it!")
        x_grid = xr.open_zarr(out_dir / "x_grid.zarr/")
        x = xr.open_zarr(out_dir / "x.zarr/")
        y = xr.open_zarr(out_dir / "y.zarr/")
        return x_grid, x, y

    
    nwp, topo, obs = get_raw_data(data_dir)

    if coarsen_topo:
        with dask.config.set(**{"array.slicing.split_large_chunks": False}):
            topo = topo.coarsen(x=coarsen_topo, y=coarsen_topo).mean(["y", "x"])

    nwp, topo, obs = sel_case_study(nwp, topo, obs, event, region)

    xbounds = (nwp["x"].min().values, nwp["x"].max().values)
    ybounds = (nwp["y"].min().values, nwp["y"].max().values)

    x_coords, y_coords = create_grid(xbounds, ybounds, res=grid_resolution)
    coords = {"x": x_coords, "y": y_coords}

    x_grid = get_x(nwp, topo, coords, nwp_interp_method=nwp_interp_method).astype(np.float32)
    x, y = get_dataset(data_dir, coarsen_topo, nwp_interp_method)
    x_grid, x, y = map(xr.Dataset.drop_encoding, (x_grid, x, y))
    x_grid, x, y = xr.align(x_grid, x, y)
    chunking = {"time": "128MB"}
    x_grid, x, y = x_grid.chunk(chunking | {"x": -1, "y": -1}), x.chunk(chunking), y.chunk(chunking)
    
    out_dir.mkdir(parents=True, exist_ok=True)
    x_grid.astype(np.float32).to_zarr(out_dir / "x_grid.zarr")
    x.astype(np.float32).to_zarr(out_dir / "x.zarr")
    y.astype(np.float32).to_zarr(out_dir / "y.zarr")
    return x_grid, x, y


def create_grid(xbounds: tuple[float], ybounds: tuple[float], res: float | int):
    x = np.arange(xbounds[0] + res / 2, xbounds[1] + res / 2, res)
    y = np.arange(ybounds[0] + res / 2, ybounds[1] + res / 2, res)
    return x, y


if __name__ == "__main__":

    x_grid, x, y = get_case_study(
        "/scratch/mch/fzanetta/data/swagp/",
        event="nw_storm",
        region="ticino",
        coarsen_topo=5,
        grid_resolution=250.0,
    )

    print(x_grid)
