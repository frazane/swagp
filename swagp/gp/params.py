import typing as tp

import jax
import jax.numpy as jnp
from flax import nnx
from flax.nnx.nnx.filterlib import All, Any, PathContains, Not, OfType
from optax._src import base

JITTER = 1e-6

A = tp.TypeVar("A")


class Param(nnx.Variable[A]):
    pass


class NonNegative(Param[A]):
    pass


class Static(nnx.Variable[A]):
    pass


class Label(nnx.Variable[A]):
    pass


def filter_paths(paths):
    def inner(p, v):
        return any(p_ in p for p_ in paths)

    return inner


def constrain_params(minval: float = 1e-5) -> base.GradientTransformation:
    def init_fn(params):
        del params
        return base.EmptyState()

    def update_fn(updates, state, params):
        if params is None:
            raise ValueError(base.NO_PARAMS_MSG)

        updates = jax.tree_util.tree_map(
            lambda p, u: jnp.where((p + u) < minval, -p + minval, u), params, updates
        )
        return updates, state

    return base.GradientTransformation(init_fn, update_fn)

def label_params(state: nnx.State):
    def inner(leaf: nnx.VariableState):
        if issubclass(leaf.type, NonNegative):
            return leaf.replace(value="nonneg")
        elif issubclass(leaf.type, nnx.Param):
            return leaf.replace(value="nn")
        elif issubclass(leaf.type, Param):
            return leaf.replace(value="others")
        else:
            raise ValueError
    return jax.tree_map(inner, state, is_leaf=lambda x: isinstance(x, nnx.VariableState))


def _init_check_params(x, param_class: type[nnx.Variable], default=0.0):
        
        def _asarray(x):
            return jnp.asarray(x, dtype="float32")

        if isinstance(x, nnx.Variable):
            return x.replace(value=_asarray(x.value))
        elif isinstance(x, jax.Array | float | int | list):
            return param_class(_asarray(x))
        elif x is None:
            return param_class(_asarray(default))
        
__all__ = [
    "All",
    "Any",
    "OfType",
    "PathContains",
    "Not",
    "Param",
    "NonNegative",
    "Static",
    "Label",
    "filter_paths",
    "constrain_params",
    "label_params",
]
