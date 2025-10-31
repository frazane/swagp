
import jax
import jax.numpy as jnp
from flax import nnx


def state_dtype(module: nnx.Module, dtype: jnp.dtype):
    state, moduledef = module.split()

    def _map_fn(x):
        if isinstance(x, jax.Array):
            return x.astype(dtype)
        else:
            return x

    state = jax.tree_map(_map_fn, state)
    return moduledef.merge(state)

__all__ = ["state_dtype"]

