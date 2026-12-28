from collections.abc import Callable
from functools import partial

import jax.numpy as jnp
import numpy as np
from jax import jit

from s2fft.sampling import s2_samples as samples


def ring_fft_jax(
    f: jnp.ndarray, nphi: np.ndarray, f_chunks_to_ftm_rows: Callable
) -> jnp.ndarray:
    r"""
    Computes the Forward Fast Fourier Transform of every :math:`\theta` ring of a grid
    with rings of several lengths, such as HEALPix and the reduced Gaussian grids. The
    number of :math:`\phi` samples never decreases from either pole to the equator, and
    the southern rings mirror the northern ones.

    Args:
        f (jnp.ndarray): Signal on the grid, its rings from north to south.

        nphi (np.ndarray): Number of :math:`\phi` samples on each :math:`\theta` ring,
            from north to south.

        f_chunks_to_ftm_rows (Callable): FFT of the rings of one length, specific to
            the grid. It takes the samples of these rings, one ring per row, and their
            length, and returns their rows of `ftm`.

    Returns:
        jnp.ndarray: Array of Fourier coefficients for all latitudes.

    """
    lengths, counts = np.unique(nphi, return_counts=True)
    # Process f chunks corresponding to polar theta rings with the same number of phi
    # samples together, north and south, to reduce size of unrolled traced computational
    # graph
    ftm_rows_north, ftm_rows_south = [], []
    start_index, end_index = 0, nphi.sum()
    for n, count in zip(lengths[:-1], counts[:-1] // 2, strict=True):
        size = count * n
        f_chunks = jnp.concatenate(
            (f[start_index : start_index + size], f[end_index - size : end_index])
        )
        ftm_rows = f_chunks_to_ftm_rows(f_chunks.reshape((2 * count, n)), n)
        ftm_rows_north.append(ftm_rows[:count])
        ftm_rows_south.append(ftm_rows[count:])
        start_index, end_index = start_index + size, end_index - size
    # Process all f chunks for the equal sized equatorial theta rings together
    f_chunks_equatorial = f[start_index:end_index].reshape((counts[-1], lengths[-1]))
    ftm_rows_equatorial = f_chunks_to_ftm_rows(f_chunks_equatorial, lengths[-1])
    # Concatenate Fourier coefficients for all latitudes, reversing southern polar set
    # to account for processing order
    return jnp.concatenate(
        (*ftm_rows_north, ftm_rows_equatorial, *ftm_rows_south[::-1])
    )


def ring_ifft_jax(
    ftm: jnp.ndarray, nphi: np.ndarray, ftm_rows_to_f_chunks: Callable
) -> jnp.ndarray:
    r"""
    Computes the Inverse Fast Fourier Transform of every :math:`\theta` ring of a grid
    with rings of several lengths, such as HEALPix and the reduced Gaussian grids. The
    number of :math:`\phi` samples never decreases from either pole to the equator, and
    the southern rings mirror the northern ones.

    Args:
        ftm (jnp.ndarray): Array of Fourier coefficients for all latitudes.

        nphi (np.ndarray): Number of :math:`\phi` samples on each :math:`\theta` ring,
            from north to south.

        ftm_rows_to_f_chunks (Callable): Inverse FFT of the rings of one length,
            specific to the grid. It takes the rows of `ftm` of these rings and their
            length, and returns their samples, one ring per row.

    Returns:
        jnp.ndarray: Signal on the grid, its rings from north to south.

    """
    lengths, counts = np.unique(nphi, return_counts=True)
    # Process ftm rows corresponding to polar theta rings with the same number of phi
    # samples together, north and south, to reduce size of unrolled traced computational
    # graph
    f_chunks_north, f_chunks_south = [], []
    start_index, end_index = 0, nphi.size
    for n, count in zip(lengths[:-1], counts[:-1] // 2, strict=True):
        ftm_rows = jnp.concatenate(
            (ftm[start_index : start_index + count], ftm[end_index - count : end_index])
        )
        f_chunks = ftm_rows_to_f_chunks(ftm_rows, n)
        f_chunks_north.append(f_chunks[:count].flatten())
        f_chunks_south.append(f_chunks[count:].flatten())
        start_index, end_index = start_index + count, end_index - count
    # Process all ftm rows for the equal sized equatorial theta rings together
    f_chunks_equatorial = ftm_rows_to_f_chunks(ftm[start_index:end_index], lengths[-1])
    # Concatenate f chunks for all theta rings together, reversing southern polar set to
    # account for processing order
    return jnp.concatenate(
        (*f_chunks_north, f_chunks_equatorial.flatten(), *f_chunks_south[::-1])
    )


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
    m = np.arange(-(L - 1), L)

    def f_chunks_to_ftm_rows(f_chunks, n):
        # Order m maps to FFT bin m mod n, and the kept orders |m| <= (n - 1) // 2 map
        # to distinct bins
        return jnp.fft.fft(f_chunks, norm="backward")[:, m % n]

    ftm = ring_fft_jax(f, nphi, f_chunks_to_ftm_rows)
    return jnp.where(np.abs(m) <= m_max[:, None], ftm, 0)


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
    m = np.arange(-(L - 1), L)

    def ftm_rows_to_f_chunks(ftm_rows, n):
        # On a ring shorter than 2L - 1 the dropped orders share FFT bins with kept
        # ones, so the spectrum is accumulated with add: a set of their zeros would
        # overwrite the kept coefficients
        fm_chunks = (
            jnp.zeros((ftm_rows.shape[0], n), dtype=ftm_rows.dtype)
            .at[:, m % n]
            .add(ftm_rows)
        )
        return jnp.fft.ifft(fm_chunks, norm="forward")

    ftm = jnp.where(np.abs(m) <= m_max[:, None], ftm, 0)
    return ring_ifft_jax(ftm, nphi, ftm_rows_to_f_chunks)
