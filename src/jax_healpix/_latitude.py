"""Unweighted scalar Legendre transforms for nonnegative harmonic orders.

The final coefficient axis uses healpy's m-major packed layout. Ring modes
end in (ring, m), as in :mod:`jax_healpix._longitude`. Limits and array shapes
are static under JIT. Ring tiles bound temporary recurrence storage.
"""

import operator

import jax
import jax.numpy as jnp

from .pixelfunc import _require_x64, ring_geometry
from .sphtfunc import Alm


def _rescale(first, second, exponent):
    """Keep a pair of consecutive recurrence states on a common binary scale."""
    largest = jnp.maximum(jnp.abs(first), jnp.abs(second))
    shift = jnp.where((largest != 0) & (largest < 2.0**-256), 256,
                      jnp.where(largest > 2.0**256, -256, 0))
    # Only three exact binary factors are needed; avoid a general ldexp for
    # every state in the degree scan.
    factor = jnp.where(shift == 256, 2.0**256,
                       jnp.where(shift == -256, 2.0**-256, 1.0))
    return first * factor, second * factor, exponent - shift


def _recover(values, exponent, active, fast_path):
    """Restore binary scales, bypassing ldexp only for wholly unscaled work."""
    if not fast_path:
        return jnp.ldexp(values, exponent)
    unscaled = jnp.all(jnp.where(active, exponent == 0, True))
    return jax.lax.cond(unscaled, lambda args: args[0],
                        lambda args: jnp.ldexp(args[0], args[1]), (values, exponent))


def _diagonals(sin, mmax):
    """Generate scaled diagonal seeds for all orders of one ring tile."""
    initial = (jnp.full_like(sin, 1.0 / jnp.sqrt(4.0 * jnp.pi)),
               jnp.zeros(sin.shape, dtype=jnp.int32))

    def step(state, m):
        diagonal, exponent = state
        next_diagonal = -sin * jnp.sqrt((2.0 * m + 3.0) / (2.0 * m + 2.0)) * diagonal
        next_diagonal, _, next_exp = _rescale(next_diagonal, jnp.zeros_like(diagonal), exponent)
        return (next_diagonal, next_exp), (diagonal, exponent)

    _, (diagonal, exponent) = jax.lax.scan(step, initial, jnp.arange(mmax + 1))
    return diagonal.T, exponent.T


def _tile(theta, values, lmax, mmax, synthesis, paired=False, fast_path=False):
    """Scan degrees for a ring tile, optionally separating degree parities."""
    x, sin = jnp.cos(theta)[:, None], jnp.sin(theta)
    orders = jnp.arange(mmax + 1)
    starts = orders * (2 * lmax + 1 - orders) // 2
    diagonal, diagonal_exp = _diagonals(sin, mmax)
    first = jnp.zeros_like(diagonal)
    second = jnp.zeros_like(diagonal)
    exponent = jnp.zeros(diagonal.shape, dtype=jnp.int32)
    batch = values.shape[:-1] if synthesis else values.shape[:-(3 if paired else 2)]
    if synthesis:
        output = jnp.zeros((*batch, theta.size, mmax + 1), dtype=values.dtype)
        if paired:
            output = (output, jnp.zeros_like(output))
    else:
        output = jnp.zeros((*batch, Alm.getsize(lmax, mmax)), dtype=values.dtype)

    def degree_step(ell, state):
        first, second, exponent, output = state
        # Inactive orders are masked below. Clamping prevents invalid square
        # roots and divisions from contaminating reverse-mode gradients.
        ell_safe = jnp.maximum(ell, orders + 2).astype(theta.dtype)
        m = orders.astype(theta.dtype)
        a = jnp.sqrt((4 * ell_safe**2 - 1) / (ell_safe**2 - m**2))
        previous_a = jnp.sqrt((4 * (ell_safe - 1)**2 - 1) /
                              ((ell_safe - 1)**2 - m**2))
        recurrent = a * (x * second - first / previous_a)
        next_value = jnp.where(ell == orders, diagonal,
                               jnp.where(ell == orders + 1,
                                         x * jnp.sqrt(2.0 * m + 3.0) * second,
                                         recurrent))
        next_exp = jnp.where(ell == orders, diagonal_exp, exponent)
        previous = jnp.where(ell == orders, 0.0, second)
        first, second, exponent = _rescale(previous, next_value, next_exp)
        active = ell >= orders
        harmonic = jnp.where(active, _recover(second, exponent, active, fast_path), 0.0)
        indices = starts + ell
        if synthesis:
            coeff = jnp.where(active, values[..., jnp.where(active, indices, 0)], 0.0)
            contribution = coeff[..., None, :] * harmonic
            if paired:
                even = ((ell - orders) % 2) == 0
                output = (output[0] + jnp.where(even, contribution, 0.0),
                          output[1] + jnp.where(even, 0.0, contribution))
            else:
                output = output + contribution
        else:
            if paired:
                even = ((ell - orders) % 2) == 0
                ring_values = jnp.where(even, values[..., 0, :, :], values[..., 1, :, :])
            else:
                ring_values = values
            contribution = jnp.sum(ring_values * harmonic, axis=-2)
            indices = jnp.where(active, indices, Alm.getsize(lmax, mmax))
            output = output.at[..., indices].set(contribution, mode="drop")
        return first, second, exponent, output

    return jax.lax.fori_loop(0, lmax + 1, degree_step,
                             (first, second, exponent, output))[3]


def _tile_blocked(theta, values, lmax, mmax, synthesis, paired, block_size, fast_path):
    """Scan fixed-width order blocks, bypassing wholly inactive degree chunks."""
    x, sin = jnp.cos(theta)[:, None], jnp.sin(theta)
    nblocks = (mmax + block_size) // block_size
    padded_orders = nblocks * block_size
    padding = padded_orders - (mmax + 1)
    diagonal, diagonal_exp = _diagonals(sin, mmax)
    diagonal = jnp.pad(diagonal, ((0, 0), (0, padding)))
    diagonal_exp = jnp.pad(diagonal_exp, ((0, 0), (0, padding)))
    batch = values.shape[:-1] if synthesis else values.shape[:-(3 if paired else 2)]
    if synthesis:
        output = jnp.zeros((*batch, theta.size, padded_orders), dtype=values.dtype)
        if paired:
            output = (output, jnp.zeros_like(output))
    else:
        pads = [(0, 0)] * values.ndim
        pads[-1] = (0, padding)
        values = jnp.pad(values, pads)
        output = jnp.zeros((*batch, Alm.getsize(lmax, mmax)), dtype=values.dtype)

    # A static loop preserves reverse-mode differentiation; the conditional
    # skips the entire inner chunk once all orders exceed the degree limit.
    chunk_size = 16
    nchunks = (lmax + chunk_size) // chunk_size

    def block_step(block, output):
        """Scan one order block and write its local results once."""
        start = block * block_size
        orders = start + jnp.arange(block_size)
        diagonal_block = jax.lax.dynamic_slice_in_dim(diagonal, start, block_size, axis=-1)
        exp_block = jax.lax.dynamic_slice_in_dim(diagonal_exp, start, block_size, axis=-1)
        first, second = jnp.zeros_like(diagonal_block), jnp.zeros_like(diagonal_block)
        exponent = jnp.zeros(diagonal_block.shape, dtype=jnp.int32)
        if synthesis:
            local = jnp.zeros((*batch, theta.size, block_size), dtype=values.dtype)
            if paired:
                local = (local, jnp.zeros_like(local))
        else:
            local = output
            ring_block = jax.lax.dynamic_slice_in_dim(values, start, block_size, axis=-1)

        def degree_step(k, state):
            """Advance all active orders by one relative degree."""
            first, second, exponent, local = state
            ell = orders + k
            ell_safe = jnp.maximum(ell, orders + 2).astype(theta.dtype)
            m = orders.astype(theta.dtype)
            a = jnp.sqrt((4 * ell_safe**2 - 1) / (ell_safe**2 - m**2))
            previous_a = jnp.sqrt((4 * (ell_safe - 1)**2 - 1) /
                                  ((ell_safe - 1)**2 - m**2))
            recurrent = a * (x * second - first / previous_a)
            next_value = jnp.where(k == 0, diagonal_block,
                                   jnp.where(k == 1, x * jnp.sqrt(2.0 * m + 3.0) * second,
                                             recurrent))
            next_exp = jnp.where(k == 0, exp_block, exponent)
            previous = jnp.where(k == 0, 0.0, second)
            first, second, exponent = _rescale(previous, next_value, next_exp)
            active = (orders <= mmax) & (ell <= lmax)
            harmonic = jnp.where(active, _recover(second, exponent, active, fast_path), 0.0)
            indices = orders * (2 * lmax + 1 - orders) // 2 + ell
            if synthesis:
                coeff = jnp.where(active, values[..., jnp.where(active, indices, 0)], 0.0)
                contribution = coeff[..., None, :] * harmonic
                if paired:
                    even = (k % 2) == 0
                    local = (local[0] + jnp.where(even, contribution, 0.0),
                             local[1] + jnp.where(even, 0.0, contribution))
                else:
                    local = local + contribution
            else:
                if paired:
                    ring_values = jnp.where((k % 2) == 0, ring_block[..., 0, :, :],
                                            ring_block[..., 1, :, :])
                else:
                    ring_values = ring_block
                contribution = jnp.sum(ring_values * harmonic, axis=-2)
                indices = jnp.where(active, indices, Alm.getsize(lmax, mmax))
                local = local.at[..., indices].set(contribution, mode="drop")
            return first, second, exponent, local

        def chunk_step(chunk, state):
            """Skip a whole chunk when none of its degree/order pairs exist."""
            def run_chunk(state):
                """Run a static number of relative-degree steps."""
                return jax.lax.fori_loop(0, chunk_size,
                                         lambda offset, carry: degree_step(chunk * chunk_size + offset, carry),
                                         state)

            return jax.lax.cond(start + chunk * chunk_size <= lmax,
                                run_chunk, lambda state: state, state)

        local = jax.lax.fori_loop(0, nchunks, chunk_step,
                                  (first, second, exponent, local))[3]
        if not synthesis:
            return local

        def write_block(target, block_values):
            """Place the block's accumulated modes in the padded output."""
            offsets = (0,) * (target.ndim - 1) + (start,)
            return jax.lax.dynamic_update_slice(target, block_values, offsets)

        if paired:
            return (write_block(output[0], local[0]), write_block(output[1], local[1]))
        return write_block(output, local)

    output = jax.lax.fori_loop(0, nblocks, block_step, output)
    if synthesis:
        if paired:
            return output[0][..., :mmax + 1], output[1][..., :mmax + 1]
        return output[..., :mmax + 1]
    return output


def _order_block_size(value):
    """Validate an optional static order width for the experimental scan."""
    if value is None:
        return None
    value = operator.index(value)
    if value < 1:
        raise ValueError("order_block_size must be positive")
    return value


def _run_tile(theta, values, lmax, mmax, synthesis, paired, block_size, fast_path):
    """Choose a rectangular control or an explicitly requested block scan."""
    if block_size is None:
        return _tile(theta, values, lmax, mmax, synthesis, paired, fast_path)
    return _tile_blocked(theta, values, lmax, mmax, synthesis, paired, block_size, fast_path)


def _inputs(theta, values, lmax, mmax, synthesis):
    """Validate static limits, floating angles and packed complex arrays."""
    _require_x64()
    lmax, mmax = operator.index(lmax), operator.index(mmax)
    if lmax < 0 or not 0 <= mmax <= lmax:
        raise ValueError("limits must satisfy 0 <= mmax <= lmax")
    theta, values = jnp.asarray(theta), jnp.asarray(values)
    if theta.ndim != 1 or theta.size == 0 or not jnp.issubdtype(theta.dtype, jnp.floating):
        raise ValueError("theta must be a nonempty one-dimensional floating-point array")
    if values.dtype != jnp.complex128:
        raise ValueError("latitude transforms currently require complex128 values")
    expected = (Alm.getsize(lmax, mmax),) if synthesis else (theta.size, mmax + 1)
    if values.ndim < len(expected) or values.shape[-len(expected):] != expected:
        raise ValueError("values have an incorrect final shape")
    return theta.astype(values.real.dtype), values, lmax, mmax


def alm_to_modes(alm, theta, lmax, mmax, *, tile_size=256, order_block_size=None, scaling_fast_path=False):
    """Synthesize unweighted ring modes from packed alms at colatitudes theta.

    Arrays have shapes ``(..., nalm)`` and ``(..., ntheta, mmax+1)``.
    Arbitrary leading batch axes are supported; theta and limits are shared.
    """
    theta, alm, lmax, mmax = _inputs(theta, alm, lmax, mmax, True)
    tile_size = operator.index(tile_size)
    if tile_size < 1:
        raise ValueError("tile_size must be positive")
    block_size = _order_block_size(order_block_size)
    tile_size = min(tile_size, theta.size)
    padding = (-theta.size) % tile_size
    tiles = jnp.pad(theta, (0, padding)).reshape((-1, tile_size))
    result = jax.lax.map(lambda t: _run_tile(t, alm, lmax, mmax, True, False, block_size, scaling_fast_path), tiles)
    result = jnp.moveaxis(result, 0, -3)
    return result.reshape((*alm.shape[:-1], -1, mmax + 1))[..., :theta.size, :]


def modes_to_alm(modes, theta, lmax, mmax, *, tile_size=256, order_block_size=None, scaling_fast_path=False):
    """Apply the unweighted transpose to ring modes in packed alm layout.

    Arrays have shapes ``(..., ntheta, mmax+1)`` and ``(..., nalm)``.
    No pixel-area or quadrature weights are applied.
    """
    theta, modes, lmax, mmax = _inputs(theta, modes, lmax, mmax, False)
    tile_size = operator.index(tile_size)
    if tile_size < 1:
        raise ValueError("tile_size must be positive")
    block_size = _order_block_size(order_block_size)
    tile_size = min(tile_size, theta.size)
    padding = (-theta.size) % tile_size
    tiles = jnp.pad(theta, (0, padding)).reshape((-1, tile_size))
    pads = [(0, 0)] * modes.ndim
    pads[-2] = (0, padding)
    mode_tiles = jnp.pad(modes, pads).reshape((*modes.shape[:-2], -1, tile_size, mmax + 1))
    mode_tiles = jnp.moveaxis(mode_tiles, -3, 0)
    initial = jnp.zeros((*modes.shape[:-2], Alm.getsize(lmax, mmax)), dtype=modes.dtype)

    def accumulate(total, args):
        return total + _run_tile(args[0], args[1], lmax, mmax, False, False, block_size, scaling_fast_path), None

    return jax.lax.scan(accumulate, initial, (tiles, mode_tiles))[0]


def healpix_alm_to_modes(alm, nside, lmax, mmax, *, tile_size=256, order_block_size=None, scaling_fast_path=False):
    """Synthesize HEALPix ring modes using explicit north/south symmetry.

    Unlike the general angle operator, geometry is fixed by ``nside``. The
    equator uses its even-degree contribution once and ring order is RING.
    """
    theta = ring_geometry(nside).theta
    theta, alm, lmax, mmax = _inputs(theta, alm, lmax, mmax, True)
    tile_size = operator.index(tile_size)
    if tile_size < 1:
        raise ValueError("tile_size must be positive")
    block_size = _order_block_size(order_block_size)
    north_theta = theta[:2 * nside]
    tile_size = min(tile_size, north_theta.size)
    padding = (-north_theta.size) % tile_size
    tiles = jnp.pad(north_theta, (0, padding)).reshape((-1, tile_size))
    even, odd = jax.lax.map(lambda t: _run_tile(t, alm, lmax, mmax, True, True, block_size, scaling_fast_path), tiles)

    def unpad(values):
        """Restore batch and ring axes after tiled recurrence evaluation."""
        values = jnp.moveaxis(values, 0, -3)
        return values.reshape((*alm.shape[:-1], -1, mmax + 1))[..., :north_theta.size, :]

    even, odd = unpad(even), unpad(odd)
    north = even[..., :-1, :] + odd[..., :-1, :]
    south = (even[..., :-1, :] - odd[..., :-1, :])[..., ::-1, :]
    return jnp.concatenate((north, even[..., -1:, :], south), axis=-2)


def healpix_modes_to_alm(modes, nside, lmax, mmax, *, tile_size=256, order_block_size=None, scaling_fast_path=False):
    """Apply the unweighted transpose of HEALPix hemisphere pairing.

    Even and odd degree sums use north+south and north-south respectively;
    the equator is included only in the even input, without a factor of half.
    """
    theta = ring_geometry(nside).theta
    theta, modes, lmax, mmax = _inputs(theta, modes, lmax, mmax, False)
    tile_size = operator.index(tile_size)
    if tile_size < 1:
        raise ValueError("tile_size must be positive")
    block_size = _order_block_size(order_block_size)
    north_theta = theta[:2 * nside]
    tile_size = min(tile_size, north_theta.size)
    padding = (-north_theta.size) % tile_size
    tiles = jnp.pad(north_theta, (0, padding)).reshape((-1, tile_size))
    north, equator = modes[..., :2 * nside - 1, :], modes[..., 2 * nside - 1:2 * nside, :]
    south = modes[..., 2 * nside:, :][..., ::-1, :]
    even = jnp.concatenate((north + south, equator), axis=-2)
    odd = jnp.concatenate((north - south, jnp.zeros_like(equator)), axis=-2)
    paired_modes = jnp.stack((even, odd), axis=-3)
    pads = [(0, 0)] * paired_modes.ndim
    pads[-2] = (0, padding)
    mode_tiles = jnp.pad(paired_modes, pads).reshape((*modes.shape[:-2], 2, -1, tile_size, mmax + 1))
    mode_tiles = jnp.moveaxis(mode_tiles, -3, 0)
    initial = jnp.zeros((*modes.shape[:-2], Alm.getsize(lmax, mmax)), dtype=modes.dtype)

    def accumulate(total, args):
        """Add one pair of hemisphere tiles to the packed coefficients."""
        return total + _run_tile(args[0], args[1], lmax, mmax, False, True, block_size, scaling_fast_path), None

    return jax.lax.scan(accumulate, initial, (tiles, mode_tiles))[0]
