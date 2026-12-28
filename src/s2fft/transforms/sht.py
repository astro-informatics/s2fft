"""
Spherical harmonic transforms on a sampling object.

The transforms are the same for every sampling. The steps that depend on the grid are
members of :class:`s2fft.sampling.abstract_sampling.AbstractSampling`.
"""

from functools import partial

import jax
import jax.numpy as jnp

from s2fft.sampling.abstract_sampling import AbstractSampling, SHTMethod
from s2fft.transforms._ftm_flm_primitive import flm_to_ftm, ftm_to_flm


@partial(jax.jit, static_argnames=("L", "reality", "L_lower", "method"))
def inverse(
    flm: jax.Array,
    L: int,
    sampling: AbstractSampling,
    spin: int = 0,
    reality: bool = False,
    L_lower: int = 0,
    method: SHTMethod = SHTMethod.JAX,
) -> jax.Array:
    r"""
    Inverse spin-spherical harmonic transform.

    Args:
        flm: Spherical harmonic coefficients, of shape :math:`(L, 2L - 1)`.
        L: Harmonic band-limit.
        sampling: Sampling of the signal.
        spin: Harmonic spin.
        reality: Whether the signal on the sphere is real. If so, conjugate symmetry is
            exploited to reduce computational costs.
        L_lower: Harmonic lower-bound. The coefficients with :math:`\ell` below it are
            not used.
        method: Method of the longitudinal FFT.

    Returns:
        Signal on the sphere, of shape ``sampling.f_shape``.

    """
    flm = apply_harmonic_normalisation(flm, L, L_lower)
    ftm = flm_to_ftm(
        flm,
        sampling.thetas,
        L=L,
        spin=spin,
        nside=sampling.nside,
        sampling=sampling.sampling,
        reality=reality,
        spmd=False,
        L_lower=L_lower,
    )
    ftm = ftm * (-1) ** jnp.abs(spin)
    if reality:
        ftm = apply_conjugate_symmetry_ftm(ftm, L, sampling.nyquist_offset)
    return sampling.longitudinal_ifft(ftm, L, reality, SHTMethod(method))


@partial(jax.jit, static_argnames=("L", "reality", "L_lower", "method"))
def forward(
    f: jax.Array,
    L: int,
    sampling: AbstractSampling,
    spin: int = 0,
    reality: bool = False,
    L_lower: int = 0,
    method: SHTMethod = SHTMethod.JAX,
) -> jax.Array:
    r"""
    Forward spin-spherical harmonic transform.

    Args:
        f: Signal on the sphere, of shape ``sampling.f_shape``.
        L: Harmonic band-limit.
        sampling: Sampling of the signal.
        spin: Harmonic spin.
        reality: Whether the signal on the sphere is real. If so, conjugate symmetry is
            exploited to reduce computational costs.
        L_lower: Harmonic lower-bound. The coefficients with :math:`\ell` below it are
            zero.
        method: Method of the longitudinal FFT.

    Raises:
        ValueError: The signal does not have the shape of the sampling.

    Returns:
        Spherical harmonic coefficients, of shape :math:`(L, 2L - 1)`.

    """
    if f.shape != sampling.f_shape:
        raise ValueError(f"{sampling} needs shape {sampling.f_shape}, got {f.shape}.")
    f, sampling = sampling.periodically_extend(f, spin)
    ftm = sampling.longitudinal_fft(f, L, reality, SHTMethod(method))
    ftm = ftm * sampling.quadrature_weights(L)[:, None]
    if reality:
        ftm = apply_conjugate_symmetry_ftm(ftm, L, sampling.nyquist_offset)
    flm = ftm_to_flm(
        ftm,
        sampling.thetas,
        L=L,
        spin=spin,
        nside=sampling.nside,
        sampling=sampling.sampling,
        reality=reality,
        spmd=False,
        L_lower=L_lower,
    )
    flm = apply_harmonic_normalisation(flm, L, L_lower)
    if reality:
        # The recursion computes the coefficients m < 0 at the other spins only.
        # In future work this jnp must become the array API to allow other methods like
        # Torch and NumPy.
        flm = jnp.where(spin == 0, apply_conjugate_symmetry_flm(flm, L), flm)
    flm = apply_spin_condition(flm, L, spin)
    return flm * (-1) ** jnp.abs(spin)


def apply_harmonic_normalisation(flm: jax.Array, L: int, L_lower: int) -> jax.Array:
    r"""Multiply the coefficients of degree :math:`\ell` by :math:`\sqrt{(2\ell+1)/4\pi}`."""
    normalisation = jnp.sqrt((2 * jnp.arange(L_lower, L) + 1) / (4 * jnp.pi))
    return flm.at[L_lower:].multiply(normalisation[:, None])


def apply_conjugate_symmetry_ftm(
    ftm: jax.Array, L: int, nyquist_offset: int
) -> jax.Array:
    """Set the modes ``m < 0`` of a real signal to the conjugates of those ``m > 0``."""
    m_zero = nyquist_offset + L - 1
    negative_modes = jnp.flip(jnp.conj(ftm[:, m_zero + 1 :]), axis=1)
    return ftm.at[:, nyquist_offset:m_zero].set(negative_modes)


def apply_conjugate_symmetry_flm(flm: jax.Array, L: int) -> jax.Array:
    r"""
    Set the coefficients ``m < 0`` of a real signal at spin 0, with
    :math:`f_{\ell, -m} = (-1)^m f_{\ell m}^*`.
    """
    signs = (-1) ** (jnp.arange(1, L) % 2)
    return flm.at[:, : L - 1].set(jnp.flip(signs * jnp.conj(flm[:, L:]), axis=1))


def apply_spin_condition(flm: jax.Array, L: int, spin: int) -> jax.Array:
    r"""Set the coefficients of degree :math:`\ell < |s|` to zero."""
    return jnp.where(jnp.arange(L)[:, None] < jnp.abs(spin), 0, flm)
