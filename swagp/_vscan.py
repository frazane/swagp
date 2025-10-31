import typing as tp

import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
from jax import lax
from jax.experimental import host_callback as hcb
from jaxtyping import Array, Shaped
from tqdm.auto import trange

BOUNDS_THRESHOLD = 1e-6

key = jr.PRNGKey(123)

TransformFunction = tp.Callable[[jax.Array], jax.Array]
Carry = tp.TypeVar("Carry")
X = tp.TypeVar("X")
Y = tp.TypeVar("Y")


def _callback(cond, func: tp.Callable, *args: tp.Any) -> None:
    _dummy_result = 0

    def _do_callback(_) -> int:
        return hcb.id_tap(func, *args, result=_dummy_result)

    def _not_callback(_) -> int:
        return _dummy_result

    _ = lax.cond(cond, _do_callback, _not_callback, operand=None)


def vscan(
    f: tp.Callable[[Carry, X], tuple[Carry, Y]],
    init: Carry,
    xs: X,
    length: int | None = None,
    reverse: bool | None = False,
    unroll: int | None = 1,
    log_rate: int | None = 10,
    log_value: bool | None = True,
) -> tuple[Carry, Shaped[Array, "..."]]:
    """
    This is based on code from this
    excellent blog post](https://www.jeremiecoullon.com/2021/01/29/jax_progress_bar/)
    """
    _xs_flat = jtu.tree_leaves(xs)
    _length = length if length is not None else len(_xs_flat[0])
    _iter_nums = jnp.arange(_length)
    _remainder = _length % log_rate

    _progress_bar = trange(_length)
    _progress_bar.set_description("Compiling...", refresh=True)

    def _set_running(args: tp.Any, transform: tp.Any) -> None:
        """Set the tqdm progress bar to running."""
        _progress_bar.set_description("Running", refresh=False)

    def _update_tqdm(args: tp.Any, transform: tp.Any) -> None:
        """Update the tqdm progress bar with the latest objective value."""
        _value, _iter_num = args
        _progress_bar.update(_iter_num)

        if log_value and _value is not None:
            # _progress_bar.set_postfix({"Value": f"{_value: .2f}"})
            _progress_bar.set_postfix(_value)

    def _close_tqdm(args: tp.Any, transform: tp.Any) -> None:
        """Close the tqdm progress bar."""
        _progress_bar.close()

    def _body_fun(carry: Carry, iter_num_and_x) -> tuple[Carry, Y]:
        # Unpack iter_num and x.
        iter_num, x = iter_num_and_x

        # Compute body function.
        carry, y = f(carry, x)

        # Conditions for iteration number.
        _is_first: bool = iter_num == 0
        _is_multiple: bool = (iter_num % log_rate == 0) & (
            iter_num != _length - _remainder
        )
        _is_remainder: bool = iter_num == _length - _remainder
        _is_last: bool = iter_num == _length - 1

        # Update progress bar, if first of log_rate.
        _callback(_is_first, _set_running, (y, log_rate))

        # Update progress bar, if multiple of log_rate.
        _callback(_is_multiple, _update_tqdm, (y, log_rate))

        # Update progress bar, if remainder.
        _callback(_is_remainder, _update_tqdm, (y, _remainder))

        # Close progress bar, if last iteration.
        _callback(_is_last, _close_tqdm, (y, None))

        return carry, y

    carry, ys = jax.lax.scan(
        _body_fun,
        init,
        (_iter_nums, xs),
        length=length,
        reverse=reverse,
        unroll=unroll,
    )

    return carry, ys
