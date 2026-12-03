from functools import partial

import jax.numpy as jnp
import numpy as np
from jax import jit

from s2fft.sampling import s2_samples as samples
from s2fft.utils._dtype_association import compatible_complex_dtype


@partial(jit, static_argnums=(1, 2, 3))
def reduced_gaussian_fft_jax(
    f: jnp.ndarray, L: int, sampling: str, n_gauss: int
) -> jnp.ndarray:
    r"""
    Computes the Forward Fast Fourier Transform of every ring of a reduced Gaussian
    grid. Ring :math:`t` keeps the orders :math:`|m| \leq` `m_max[t]` of
    :func:`~s2fft.sampling.s2_samples.m_max_reduced_gaussian` and the others are set to
    zero, as ECMWF's ectrans does after its direct FFT. The rings of one length are
    transformed together, in one batched FFT.

    Args:
        f (jnp.ndarray): Signal on the reduced Gaussian grid, its rings from north to
            south, each from :math:`\phi = 0`.

        L (int): Harmonic band-limit.

        sampling (str): Sampling scheme, "octahedral" or "reduced_gaussian".

        n_gauss (int): Gaussian grid number :math:`N`, the number of :math:`\theta`
            rings between a pole and the equator.

    Returns:
        jnp.ndarray: Array of Fourier coefficients for all latitudes, with shape
        :math:`[2N, 2L-1]` and indexing :math:`[\theta, L - 1 + m]`.

    Raises:
        ValueError: If the length of `f` differs from the number of samples of the
            grid.

    """
    nphi = samples.nphi_reduced_gaussian(sampling, n_gauss)
    if f.shape[-1] != nphi.sum():
        raise ValueError(
            f"Signal of {f.shape[-1]} samples, but sampling={sampling} with "
            f"n_gauss={n_gauss} has {nphi.sum()} samples."
        )
    m_max = samples.m_max_reduced_gaussian(L, sampling, n_gauss)
    ring_starts = np.cumsum(nphi) - nphi
    m = np.arange(-(L - 1), L)
    ftm = jnp.zeros((nphi.size, 2 * L - 1), dtype=compatible_complex_dtype(f))
    for n in np.unique(nphi):
        rings = np.flatnonzero(nphi == n)
        fm = jnp.fft.fft(f[ring_starts[rings, None] + np.arange(n)], norm="backward")
        # Order m maps to FFT bin m mod n, and the kept orders |m| <= (n - 1) // 2 map
        # to distinct bins
        ftm = ftm.at[rings].set(
            jnp.where(np.abs(m) <= m_max[rings, None], fm[:, m % n], 0)
        )
    return ftm


@partial(jit, static_argnums=(1, 2, 3))
def reduced_gaussian_ifft_jax(
    ftm: jnp.ndarray, L: int, sampling: str, n_gauss: int
) -> jnp.ndarray:
    r"""
    Computes the Inverse Fast Fourier Transform of every ring of a reduced Gaussian
    grid. Ring :math:`t` takes the orders :math:`|m| \leq` `m_max[t]` of
    :func:`~s2fft.sampling.s2_samples.m_max_reduced_gaussian` and drops the others, as
    ECMWF's ectrans does before its inverse FFT. The rings of one length are
    transformed together, in one batched FFT.

    Args:
        ftm (jnp.ndarray): Array of Fourier coefficients for all latitudes, with shape
            :math:`[2N, 2L-1]` and indexing :math:`[\theta, L - 1 + m]`.

        L (int): Harmonic band-limit.

        sampling (str): Sampling scheme, "octahedral" or "reduced_gaussian".

        n_gauss (int): Gaussian grid number :math:`N`, the number of :math:`\theta`
            rings between a pole and the equator.

    Returns:
        jnp.ndarray: Signal on the reduced Gaussian grid, its rings from north to
        south, each from :math:`\phi = 0`.

    """
    nphi = samples.nphi_reduced_gaussian(sampling, n_gauss)
    m_max = samples.m_max_reduced_gaussian(L, sampling, n_gauss)
    ring_starts = np.cumsum(nphi) - nphi
    m = np.arange(-(L - 1), L)
    f = jnp.zeros(int(nphi.sum()), dtype=ftm.dtype)
    for n in np.unique(nphi):
        rings = np.flatnonzero(nphi == n)
        # On a ring shorter than 2L - 1 the dropped orders share FFT bins with kept
        # ones, so the spectrum is accumulated with add: a set of their zeros would
        # overwrite the kept coefficients
        fm = (
            jnp.zeros((rings.size, n), dtype=ftm.dtype)
            .at[:, m % n]
            .add(jnp.where(np.abs(m) <= m_max[rings, None], ftm[rings], 0))
        )
        f = f.at[ring_starts[rings, None] + np.arange(n)].set(
            jnp.fft.ifft(fm, norm="forward")
        )
    return f
