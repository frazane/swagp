import pickle
import typing as tp
from pathlib import Path

import numpy as np
import xarray as xr
from scipy import stats

TRAIN_TIME = slice(None, "2021-12-30T23:00")
VAL_TIME = slice("2022-01-01T00:00", "2022-12-30T23:00")
TEST_TIME = slice("2023-01-01T00:00", None)

BOUNDS_THRESHOLD = 1e-6



class Partitioner:
    indexers: dict[str, dict[str, tp.Sequence | slice]]

    def __init__(self, da: xr.DataArray, station_split: list[int] = [0.7, 0.9], seed: int = 0) -> None:
        self.indexers = train_val_test_split(da, station_split, seed)
    
    def get(self, *args: xr.Dataset, p: str):
        args = list(ds.sel(self.indexers[p]) for ds in args)
        return args[0] if len(args) == 1 else args
    
    def pickle(self, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "partitioner.pkl", "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def from_pickle(dir: Path) -> "Partitioner":
        with open(dir / "partitioner.pkl", "rb") as f:
            out = pickle.load(f)
        return out
    

def split_stations(
    da: xr.DataArray,
    sections: list[int] = [0.7, 0.9],
    seed: int = 0,
) -> tuple[xr.DataArray]:
    """Stratified splitting based on values on the tail of the distribution."""

    rng = np.random.default_rng(seed)
    ds_station_max = da.quantile(0.999, "time")
    bins = [-np.inf, *ds_station_max.quantile([0.25, 0.5, 0.75], "station").values, np.inf]
    groups = da["station"].groupby_bins(ds_station_max, bins=bins)
    train = []
    val = []
    test = []
    for _, data in groups:
        n = data.values.shape[0]
        data = data.sortby(data)
        idx_perm = rng.permutation(np.arange(n, dtype=int))
        indices = [int(n * v) for v in sections]
        train_idx, val_idx, test_idx = np.array_split(idx_perm, indices)
        train.append(data[train_idx])
        val.append(data[val_idx])
        test.append(data[test_idx])

    train = xr.concat(train, dim="station")
    val = xr.concat(val, dim="station")
    test = xr.concat(test, dim="station")

    return train, val, test


def train_val_test_split(
    da: xr.DataArray, station_split: list[int] = [0.7, 0.9], seed: int = 0
):
    train_stations, val_stations, test_stations = split_stations(
        da, sections=station_split, seed=seed
    )
    split_indexers = {}
    split_indexers["train"] = {"time": TRAIN_TIME, "station": train_stations}
    split_indexers["val_context"] = {"time": VAL_TIME, "station": train_stations}
    split_indexers["val_target"] = {"time": VAL_TIME, "station": val_stations}
    split_indexers["test_context"] = {
        "time": TEST_TIME,
        "station": xr.concat([train_stations, val_stations], dim="station"),
    }
    split_indexers["test_target"] = {"time": TEST_TIME, "station": test_stations}

    for split in split_indexers:
        split_indexers[split]["station"] = np.sort(split_indexers[split]["station"])

    return split_indexers




class QuantileTransformer:

    def __init__(self, quantiles, references) -> None:
        self.quantiles = quantiles
        self.references = references
        self.lower_bound_q = self.quantiles[0]
        self.upper_bound_q = self.quantiles[-1]
        self.precision = np.finfo(np.float64).eps

    @classmethod
    def fit(cls, data, axis=0, n_quantiles=1000) -> "QuantileTransformer":
        references = np.linspace(0.0, 1.0, n_quantiles)
        quantiles = np.nanquantile(data, references, axis=axis).reshape(-1)
        return cls(quantiles, references)

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Transform tp.Any empirical distribution into approximately
        normally distributed using quantile mapping.
        """
        x_shape = x.shape
        lower_bounds_idx = x - BOUNDS_THRESHOLD < self.lower_bound_q
        upper_bounds_idx = x + BOUNDS_THRESHOLD > self.upper_bound_q
        x = 0.5 * (
            np.interp(x.ravel(), self.quantiles, self.references)
            - np.interp(-x.ravel(), -self.quantiles[::-1], -self.references[::-1])
        ).reshape(x_shape)
        x = np.where(lower_bounds_idx, 0, x)
        x = np.where(upper_bounds_idx, 1, x)
        x = stats.norm.ppf(x.reshape(x_shape))
        clip_min = stats.norm.ppf(BOUNDS_THRESHOLD - self.precision)
        clip_max = stats.norm.ppf(1 - (BOUNDS_THRESHOLD - self.precision))
        x = np.clip(x, clip_min, clip_max)
        return x

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        """Inverse of the transformation (from normal to original)."""
        x_shape = x.shape
        x = stats.norm.cdf(x)
        lower_bounds_idx = x - BOUNDS_THRESHOLD < 0
        upper_bounds_idx = x + BOUNDS_THRESHOLD > 1
        x = np.interp(x.ravel(), self.references, self.quantiles).reshape(x_shape)
        x = np.where(lower_bounds_idx, self.lower_bound_q, x)
        x = np.where(upper_bounds_idx, self.upper_bound_q, x)
        return x
    
    def pickle(self, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "quantile_transformer.pkl", "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def from_pickle(dir: Path) -> "QuantileTransformer":
        with open(dir / "quantile_transformer.pkl", "rb") as f:
            out = pickle.load(f)
        return out
    

class QuantileTransformer:

    def __init__(self, quantiles, references) -> None:
        self.quantiles = quantiles
        self.references = references
        self.lower_bound_q = self.quantiles[0]
        self.upper_bound_q = self.quantiles[-1]
        self.precision = np.finfo(np.float64).eps

    @classmethod
    def fit(cls, data, axis=0, n_quantiles=1000) -> "QuantileTransformer":
        references = np.linspace(0.0, 1.0, n_quantiles)
        quantiles = np.nanquantile(data, references, axis=axis).reshape(-1)
        return cls(quantiles, references)

    def transform(self, x: np.ndarray) -> np.ndarray:
        """Transform tp.Any empirical distribution into approximately
        normally distributed using quantile mapping.
        """
        x_shape = x.shape
        lower_bounds_idx = x - BOUNDS_THRESHOLD < self.lower_bound_q
        upper_bounds_idx = x + BOUNDS_THRESHOLD > self.upper_bound_q
        x = 0.5 * (
            np.interp(x.ravel(), self.quantiles, self.references)
            - np.interp(-x.ravel(), -self.quantiles[::-1], -self.references[::-1])
        ).reshape(x_shape)
        x = np.where(lower_bounds_idx, 0, x)
        x = np.where(upper_bounds_idx, 1, x)
        x = stats.norm.ppf(x.reshape(x_shape))
        clip_min = stats.norm.ppf(BOUNDS_THRESHOLD - self.precision)
        clip_max = stats.norm.ppf(1 - (BOUNDS_THRESHOLD - self.precision))
        x = np.clip(x, clip_min, clip_max)
        return x

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        """Inverse of the transformation (from normal to original)."""
        x_shape = x.shape
        x = stats.norm.cdf(x)
        lower_bounds_idx = x - BOUNDS_THRESHOLD < 0
        upper_bounds_idx = x + BOUNDS_THRESHOLD > 1
        x = np.interp(x.ravel(), self.references, self.quantiles).reshape(x_shape)
        x = np.where(lower_bounds_idx, self.lower_bound_q, x)
        x = np.where(upper_bounds_idx, self.upper_bound_q, x)
        return x
    
    def pickle(self, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "quantile_transformer.pkl", "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def from_pickle(dir: Path) -> "QuantileTransformer":
        with open(dir / "quantile_transformer.pkl", "rb") as f:
            out = pickle.load(f)
        return out
    

class NormalTransformer:

    def __init__(self, loc, scale) -> None:
        self.loc = loc
        self.scale = scale

    @classmethod
    def fit(cls, data, axis=0) -> "QuantileTransformer":
        loc = np.nanmean(data, axis=axis)
        scale = np.nanstd(data, axis=axis)
        return cls(loc, scale)
    
    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.loc) / self.scale

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return x * self.scale + self.loc
    
    def pickle(self, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "normal_transformer.pkl", "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def from_pickle(dir: Path) -> "QuantileTransformer":
        with open(dir / "normal_transformer.pkl", "rb") as f:
            out = pickle.load(f)
        return out
    

class Standardizer:

    def __init__(self, loc: np.ndarray, scale: np.ndarray):

        self.loc = loc
        self.scale = scale

    @classmethod
    def fit(cls, x: np.ndarray, axis: tuple | None = None) -> "Standardizer":
        return cls(np.nanmean(x, axis), np.nanstd(x, axis))
    
    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.loc) / self.scale
    
    def inv_transform(self, x: np.ndarray) -> np.ndarray:
        return x * self.scale + self.loc
    
    def pickle(self, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "standardizer.pkl", "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def from_pickle(dir: Path) -> "Standardizer":
        with open(dir / "standardizer.pkl", "rb") as f:
            out = pickle.load(f)
        return out
    
