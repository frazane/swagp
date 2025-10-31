import functools as ft
import os
import typing as tp
from multiprocessing import Pool
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.io.shapereader as shapereader
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import scoringrules as sr
import tqdm.auto as tqdm
import xarray as xr
from cartopy.mpl.geoaxes import GeoAxes
from matplotlib.colors import BoundaryNorm
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Rectangle

# plt.rcParams["figure.dpi"] = 300
# plt.rcParams["text.usetex"] = True
# plt.rcParams["text.latex.preamble"] = r"\usepackage{amsfonts}"
# plt.rcParams["font.family"] = "serif"
# plt.rcParams["font.serif"] = "Computer Modern Roman"


COLORS = ["#004D40", "#004D40"]
rl_cmap = mcolors.ListedColormap(
    [
        "#0066ff",
        "#0099ff",
        "#00ccff",
        "#00cc00",
        "#00ff00",
        "#ffff00",
        "#ffcc33",
        "#ff9933",
        "#ff0033",
        "#ff0066",
        "#ff0099",
        "#ff00ff",
        "#cc00ff",
    ]
)
rl_norm = np.array([0, 10, 20, 30, 40, 50, 60, 75, 90, 110, 130, 150, 190, 220]) / 3.6
rl_norm = mcolors.BoundaryNorm(rl_norm.astype(int), len(rl_cmap.colors))


def pit_histogram(
    pred: np.ndarray,
    obs: np.ndarray,
    ax: plt.Axes,
    crps: bool = True,
    bins: int = 100,
    threshold: float | None = None,
) -> plt.Axes:

    pit = np.mean(pred <= obs[..., None], axis=-1)

    if threshold:
        pit_thresh = np.mean(pred <= threshold, axis=-1)
        pit_thresh = np.where(pit_thresh == 1.0, np.nan, pit_thresh)
        pit = (pit - pit_thresh) / (1 - pit_thresh)
        pit[obs <= threshold] = np.nan

    pit[np.isnan(obs) | np.isnan(pred).any(axis=-1)] = np.nan

    ax.hist(np.array(pit.ravel()), density=True, bins=bins)
    ax.set_aspect("auto")

    if crps:
        if threshold:
            crps_ = sr.twcrps_ensemble(pred, obs, lambda x: np.maximum(threshold, x))
            res = np.nanmean(crps_)
            del crps_
            ax.text(0.1, 0.9, f"twCRPS: {res:.03}", transform=ax.transAxes)
        else:
            res = np.nanmean(sr.crps_ensemble(pred, obs))
            ax.text(0.1, 0.9, f"CRPS: {res:.03}", transform=ax.transAxes)

    return ax


def reliability_diagram(
    pred: np.ndarray,
    obs: np.ndarray,
    threshold: float,
    ax: plt.Axes,
    bins: int = 10,
    annotate: bool = True,
) -> plt.Axes:
    # TODO: add sharpness histogram
    pred = np.asarray(pred).reshape(-1, pred.shape[-1])
    obs = np.asarray(obs).reshape(-1)
    mask = np.isnan(pred).any(-1) | np.isnan(obs)
    pred = (pred >= threshold).mean(axis=-1)
    obs = (obs >= threshold).astype(float)
    pred = pred[~mask]
    obs = obs[~mask]
    bin_edges = np.linspace(0, 1 + 1e-5, bins + 1)
    bin_indices = np.digitize(pred, bin_edges) - 1
    bin_counts = np.bincount(bin_indices, minlength=bins).astype(float)
    bin_counts[bin_counts == 0.0] = np.nan
    bin_true_probs = np.bincount(bin_indices, weights=obs, minlength=bins) / bin_counts
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_true_probs[bin_counts < 10] = np.nan

    ax.plot(bin_centers, bin_true_probs, marker="o", linestyle="-")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    if annotate:
        ax.set(xlabel="Forecast probability", ylabel="Observed relative frequency")
        ax.set_title(f"Reliability diagram (threshold = {threshold} m/s)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect(1)
    return ax


def crps_histogram(
    pred: np.ndarray,
    obs: np.ndarray,
    bins: int = 100,
    out_fn: Path | None = None,
    threshold: float | None = None,
) -> plt.Axes:
    pred = np.asarray(pred)
    obs = np.asarray(obs)

    if threshold:
        pred[pred < threshold] = obs[pred < threshold]

    fig, ax = plt.subplots()
    crps = sr.crps_ensemble(pred, obs, backend="numba")
    ax.hist(np.array(crps.ravel()), density=True, bins=bins)
    crps_mean = np.nanmean(crps)
    ax.set_title(
        f"CRPS: {crps_mean:.03} - Busts (CRPS > 5 m/s): {np.nanmean(crps > 5.0):.02}"
    )
    ax.set_yscale("log")

    if out_fn:
        plt.savefig(out_fn)

    return ax


def meteograms(
    pred: xr.DataArray,
    obs: xr.DataArray,
    stations: list[str],
    out_dir: Path,
    baselines: dict[str, xr.DataArray] | None = None,
    dates: list[str] | int = 4,
    length_days: int = 5,
    verbose: bool = True,
    seed: int = 123,
):
    out_dir.mkdir(parents=True, exist_ok=True)

    pbar = tqdm.tqdm(stations, desc="Writing meteograms", disable=not verbose)
    for station in pbar:
        pred_, obs_ = pred.sel(station=station), obs.sel(station=station)
        if baselines:
            baselines_ = {k: v.sel(station=station) for k, v in baselines.items()}
        else:
            baselines_ = None

        fig, ax = meteograms_station(
            pred_,
            obs_,
            baselines=baselines_,
            dates=dates,
            length_days=length_days,
            out_dir=out_dir,
            seed=seed,
        )
        pbar.set_postfix({"station": station})
        plt.close()
        plt.clf()
        plt.cla()


def meteograms_station(
    pred: xr.DataArray,
    obs: xr.DataArray,
    baselines: dict[str, xr.DataArray] | None = None,
    dates: list[str] | int = 4,
    length_days: int = 5,
    out_dir: Path | None = None,
    seed: int = 123,
):
    rng = np.random.default_rng(seed)

    if isinstance(dates, int):
        dates = rng.choice(obs["time"].dt.date[: -length_days * 48], dates)
        dates = np.sort(dates).astype("datetime64[h]")
    else:
        dates = np.array(dates).astype("datetime64[h]")

    fig, axs = plt.subplots(len(dates), figsize=(12, 7), layout="constrained")
    for i, (date, ax) in enumerate(zip(dates, axs)):
        ax: plt.Axes
        try:
            t = date + np.arange(length_days * 24, dtype="timedelta64[h]")
            obs_ = obs.sel(time=t)
        except KeyError:
            continue

        ax = meteogram_station_timerange(
            pred.sel(time=t), obs_, ax, baselines, draw_labels=True if i == 0 else False
        )

    fig.legend(ncols=2)
    title = f"Station: {obs['station_name'].values}   -    "
    title += f"Elevation: {obs['elevation'].values} m.a.s.l."
    title = fig.suptitle(
        title, ha="left", x=0, y=1.3, weight="bold", transform=axs[0].transAxes
    )
    fig.supylabel(r"Wind gust [ms$^{-1}$]")
    fig.supxlabel("Time")
    if out_dir:
        plt.savefig(
            out_dir / f"meteograms_{obs['station'].values}.png",
            bbox_extra_artists=[title],
        )
    return fig, ax


def meteogram_station_timerange(
    pred: xr.DataArray,
    obs: xr.DataArray,
    ax: plt.Axes,
    baselines: dict[str, xr.DataArray] | None = None,
    draw_labels: bool = True,
):

    if "realization" in pred.dims:
        pred_mean = pred.median("realization")
        pred_q90 = pred.quantile(0.9, "realization")
        pred_q10 = pred.quantile(0.1, "realization")
    else:
        pred_mean = pred

    t = obs["time"].values
    ax.plot(
        obs["time"].values,
        obs,
        label="Observation" if draw_labels else "",
        c="#D81B60",
        ls="--",
    )
    ax.plot(
        pred["time"].values,
        pred_mean.values,
        label="Median prediction" if draw_labels else "",
        c="#1E88E5",
    )
    if "realization" in pred.dims:
        ax.fill_between(
            pred["time"].values,
            pred_q10.values,
            pred_q90.values,
            label="q10-q90" if draw_labels else "",
            color="#1E88E5",
            alpha=0.3,
        )
    # ax.text(0.01, 0.85, t[0], transform=ax.transAxes, weight="bold")

    if baselines:
        for j, k in enumerate(baselines):
            ax.plot(
                baselines[k].sel(time=t)["time"].values,
                baselines[k].sel(time=t).values,
                label=k if draw_labels else "",
                color=COLORS[j],
            )

    _, ymax = ax.get_ylim()
    if not ("error" in obs.name or "corr" in obs.name):
        ax.set_ylim(0.0, max(ymax, 10.0))

    return ax


def plot_field(
    grid_data: xr.DataArray,
    station_data: xr.DataArray | None = None,
    filename: str | None = None,
    **imshow_kwargs: tp.Any,
) -> tuple[Figure, GeoAxes]:
    # crs
    crs = ccrs.epsg(2056)
    e, n = grid_data["x"].values, grid_data["y"].values
    crs.bounds = (e.min(), e.max(), n.min(), n.max())

    # prepare figure
    fig, ax = plt.subplots(1, 1, subplot_kw=dict(projection=crs))
    ax: GeoAxes
    ax.set_extent(crs.bounds, crs=crs)
    ax = add_borders(ax)

    kwargs = dict(ax=ax, **imshow_kwargs)
    grid_data.plot.imshow(**kwargs)
    ax.set_xticks(ax.get_xticks()[1:-1])
    ax.set_yticks(ax.get_yticks()[1:-1])
    timestamp = grid_data.coords["time"].values.astype("datetime64[us]").item()
    ts_pretty = timestamp.strftime("%d %h %Y - %H:%M UTC")
    ax.set_title(f"{ts_pretty}")

    if filename is not None:
        plt.savefig(filename, bbox_inches="tight")
    return fig, ax


def animate_field(
    grid_data: xr.DataArray,
    station_data: xr.DataArray | None = None,
    out_dir: str = "",
    filename: str = "animation.gif",
    norm=rl_norm,
    cmap=rl_cmap,
    **imshow_kwargs: tp.Any,
):
    out_dir = out_dir.as_posix() if isinstance(out_dir, Path) else out_dir

    # dask + multiprocessing for plots result in deadlocks
    grid_data = grid_data.compute()
    station_data = station_data if station_data is None else station_data.compute()

    write_func = ft.partial(
        _write_func,
        grid_data=grid_data,
        station_data=station_data,
        out_dir=out_dir,
        **(imshow_kwargs | {"cmap": cmap, "norm": norm}),
    )

    with Pool(20) as ppool:
        ppool.map(write_func, range(len(grid_data["time"])))

    # create animation
    os.system(f"convert -delay 40 -loop 0 {out_dir}/_out*.png {out_dir}/{filename}")
    os.system(f"rm -rf {out_dir}/_out*.png")


def _write_func(i, grid_data=None, station_data=None, out_dir=None, **im_kwargs):
    fig, ax = plot_field(grid_data.isel(time=i), station_data, **im_kwargs)
    timestamp = grid_data["time"][i].values.astype("datetime64[us]").item()
    ts_fn = timestamp.strftime("%Y%m%d%H%M")
    ts_pretty = timestamp.strftime("%d %h %Y - %H:%M UTC")
    ax.set_title(f"{ts_pretty}")
    fig.savefig(out_dir + f"/_out_{ts_fn}.png", bbox_inches="tight")
    return 0


def add_borders(ax: GeoAxes) -> GeoAxes:
    countriesfn = shapereader.natural_earth(
        resolution="10m", category="cultural", name="admin_0_countries"
    )
    reader = shapereader.Reader(countriesfn)
    countries = reader.records()
    shps = []
    for c in countries:
        if c.attributes["NAME_EN"] in [
            "Switzerland",
            "France",
            "Austria",
            "Italy",
            "Germany",
        ]:
            shps.append(c.geometry)

    ax.add_geometries(
        shps, crs=ccrs.PlateCarree(), edgecolor="k", facecolor="none", alpha=0.8, lw=0.5
    )
    return ax





def to_fixed_width(n, max_width, allow_overflow=True, do_round=True):
    if do_round:
        for i in range(max_width - 2, -1, -1):
            str0 = f"{n:.{i}f}"
            if len(str0) <= max_width:
                break
    else:
        str0 = f"{n:.42f}"
        int_part_len = str0.index(".")
        str0 = (
            str0[:max_width] if int_part_len <= max_width - 2 else str0[:int_part_len]
        )
    if (not allow_overflow) and (len(str0) > max_width):
        raise OverflowError(
            "Impossible to represent in fixed-width non-scientific format"
        )
    return str0


def axes_set(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["top"].set_color("0.5")
    ax.spines["right"].set_color("0.5")
    ax.spines["bottom"].set_color("0.5")
    ax.spines["left"].set_color("0.5")
    return ax


def scorecard(
    models: list,
    variables: list,
    data: np.ndarray,
    var_long: list,
    size: int = 17,
    ratio: float = 2.3,
    wspace: float = 0.04,
    hspace: float = 0.1,
    boundaries: list = [-50, -20, -10, -5, -2, -1, 1, 2, 5, 10, 20, 50],
    cmap: str = "RdBu_r",
    ncolors: int = 13,
    extend: str = "both",
    clip: bool = False,
    do_round: bool = False,
    dpi: int = 400,
    filename: str = "test.png",
):
    """Create a scorecard plot.
    
    Parameters
    ----------
    models : list
        List of model names.
    variables : list
        List of variable names.
    data : np.ndarray
        3D array of shape (n_models, n_variables, n_leadtimes).
    var_long : list
        List of long variable names.
    size : int, optional
        Size of the figure, by default 17.
    ratio : float, optional
        Ratio of the figure, by default 2.3.
    wspace : float, optional
        Width space between subplots, by default 0.04.
    hspace : float, optional
        Height space between subplots, by default 0.1.
    boundaries : list, optional
        List of boundaries for the colorbar, by default [-50, -20, -10, -5, -2, -1, 1, 2, 5, 10, 20, 50].
    cmap : str, optional
        Colormap, by default "RdBu_r".
    ncolors : int, optional
        Number of colors, by default 13.
    extend : str, optional
        Extend of the colorbar, by default "both".
    clip : bool, optional
        Clip the colorbar, by default False.
    do_round : bool, optional
        Round the values, by default False.
    dpi : int, optional
        DPI of the figure, by default 400.
    filename : str, optional
        Filename of the figure, by default "test.png".

    
    """

    n_models = len(models)

    # figure layout
    fig = plt.figure(figsize=(size, size / ratio))
    gs_main = GridSpec(1, 2, width_ratios=[1, 4.5], wspace=wspace / 4)
    gs_card = GridSpecFromSubplotSpec(
        n_models, 4, subplot_spec=gs_main[1], wspace=wspace, hspace=hspace
    )
    gs_models = GridSpecFromSubplotSpec(
        2,
        1,
        subplot_spec=gs_main[0],
        height_ratios=[5, 5],
        hspace=hspace / (n_models / 2),
    )

    # colors
    norm = BoundaryNorm(boundaries, ncolors=ncolors, extend=extend, clip=clip)
    cmap = plt.get_cmap(cmap, ncolors)

    # leftside models list
    ax = fig.add_subplot(gs_models[0])
    ax = axes_set(ax)
    ax.set_title("")
    ax = fig.add_subplot(gs_models[1])
    ax = axes_set(ax)

    # scorecard
    for row, model in enumerate(models):
        for col, var in enumerate(variables):
            _data = data[row : row + 1, col, :]
            ax = fig.add_subplot(gs_card[row, col])
            ax = axes_set(ax)
            if col == 0:
                ax.set_ylabel(
                    f"{model}",
                    rotation="horizontal",
                    labelpad=10,
                    ha="right",
                    va="center",
                )

            if row == 0:
                ax.set_title(f"{var}", pad=25)
                ax.text(
                    0.5,
                    1.13,
                    var_long[col],
                    fontsize=9,
                    ha="center",
                    va="bottom",
                    transform=ax.transAxes,
                )

            img = ax.imshow(
                (_data - data[0:1, col]) / data[0:1, col] * 100,
                cmap=cmap,
                norm=norm,
                aspect="auto",
            )
            if row == len(models) - 1:
                ax.set_xlabel(f"Leadtime [days]")
                ax.set_xticks([0, 1, 2, 3, 4])

            for j, i in np.ndindex(_data.shape):
                rect = Rectangle(
                    (i - 0.5, j - 0.5), 1, 1, lw=2, ec="0.9", fc="None"
                )
                ax.add_patch(rect)
                txt = to_fixed_width(_data[j, i], 4, do_round=do_round)
                ax.text(i, j, txt, ha="center", va="center")

    # colorbar
    x0, _, xw, _ = x0, _, xw, _ = gs_card[-1, :].get_position(fig).bounds
    cax = fig.add_axes([x0 + 0.1, 0.0, xw - 0.2, 0.02])
    cb = fig.colorbar(img, cax, orientation="horizontal", extend=extend)
    cb.set_label(
        r"Better $\longleftarrow$ % difference in RMSE vs IFS HRES $\longrightarrow$ Worse",
        labelpad=5,
        fontsize=10,
    )
    cb.set_ticks(boundaries)

    # save
    plt.savefig(filename, dpi=dpi, bbox_inches="tight")


__all__ = ["plot_field", "animate_field", "rl_cmap", "rl_norm"]
