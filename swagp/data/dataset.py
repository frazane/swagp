import dataclasses
import typing as tp

import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import numpy as np
import pandas as pd
import xarray as xr
from flax import nnx

Array = jax.Array | np.ndarray


@jtu.register_pytree_node_class
@dataclasses.dataclass
class Dataset:
    x: Array
    y: Array | None
    mask: Array | None
    x_aux: dict[str, tp.Any]
    y_aux: dict[str, tp.Any]

    @classmethod
    def from_xarray(cls, x: xr.Dataset, y: xr.Dataset | None = None):
        mask = None; y_aux = None
        x = x.compute()

        def _reshape(x: xr.Dataset) -> xr.DataArray:
            return x.to_array("v").transpose(..., "point", "v")

        if "station" in x.dims:
            x = x.rename({"station": "point"})
        elif "x" in x.dims and "y" in x.dims:
            x = x.stack(point=["y", "x"])

        x: xr.DataArray = _reshape(x)
        x_aux = {"dims": tuple(x.dims), "coords": x.coords}
        x = x.values

        if y is not None:
            y: xr.DataArray = _reshape(y.compute().rename({"station":"point"}))
            y_aux = {"dims": tuple(y.dims), "coords": y.coords}
            y = y.values
            if np.any((mask := np.isnan(y))):
                mask = mask
                # y = y.fillna(-99.)

        return cls(x, y, mask, x_aux, y_aux)

    def to_xarray(self):
        if self.y is None:
            return self._x_xarray
        else:
            return self._x_xarray, self._y_xarray

    def tree_flatten(self):
        children = (self.x, self.y, self.mask)
        aux = (self.x_aux, self.y_aux)
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children, *aux)

    def __repr__(self) -> str:
        out = f"Dataset(x={self.x.shape}, y={self.y.shape}, dims={self.x_aux['dims']})"
        return out
    
    def astype(self, dtype):
        self.x = self.x.astype(dtype)
        if self.y is not None:
            self.y = self.y.astype(dtype)
        return self

    def wrap_pred(self, pred, name="var") -> xr.DataArray:
        dims = self.x_aux["dims"][:-1]
        coords = dict(self.x_aux["coords"]).copy()
        coords.pop("v")
        pred = xr.DataArray(pred, coords, dims + ("realization",), name=name)
        if isinstance(pred.indexes["point"], pd.MultiIndex):
            pred = pred.unstack("point").transpose(..., "y", "x", "realization")
        else:
            pred = pred.rename({"point": "station"}).transpose(..., "station", "realization")
        return pred

    @property
    def _y_xarray(self) -> xr.Dataset:
        return (
                xr.DataArray(self.y, **self.y_aux)
                .to_dataset("v")
                .rename({"point": "station"})
            )
    
    @property
    def _x_xarray(self) -> xr.Dataset:
        x = xr.DataArray(self.x, **self.x_aux).to_dataset("v")
        if "time" in x.dims:
            for v in x.data_vars:
                x[v] = x[v][0] if "static" in v else x[v]

        if isinstance(x.indexes["point"], pd.MultiIndex):
            x = x.unstack("point").transpose(..., "y", "x")
        else:
            x = x.rename({"point": "station"})
        
        return x