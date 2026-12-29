from abc import ABC, abstractmethod
from enum import StrEnum
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from s2fft.sampling import s2_samples


class SHTMethod(StrEnum):
    """
    Method of the longitudinal FFTs. The members are strings, so ``"jax"`` and
    ``SHTMethod.JAX`` are the same argument.

    ``JAX_CUDA`` selects the HEALPix FFT of the s2fft CUDA plug-in. The two methods are
    the same on the other samplings.
    """

    JAX = "jax"
    JAX_CUDA = "jax_cuda"


class AbstractSampling(ABC):
    r"""
    Sampling of the sphere by rings of constant co-latitude.

    A sampling holds its grid, and the steps of a transform that depend on the grid. The
    band-limit, the spin and the reality of the signal are arguments of the transforms
    :func:`s2fft.transforms.sht.forward` and :func:`s2fft.transforms.sht.inverse`.
    Concrete samplings are frozen dataclasses registered as JAX pytrees without leaves,
    with ``jax.tree_util.register_static``. With ``jax.tree_util.register_dataclass``,
    two classes with the same fields are equal for JAX, and ``jax.jit`` can return the
    result of the other class.

    Attributes:
        n_theta: Number of rings. This is an annotation and not an abstract property,
            since a dataclass field cannot override an inherited property.
        nside: HEALPix Nside resolution parameter, and None for the other samplings.

    """

    n_theta: int
    nside: int | None

    @property
    @abstractmethod
    def sampling(self) -> str:
        """Name of the scheme in the string based API, for the latitudinal step."""

    @property
    @abstractmethod
    def thetas(self) -> np.ndarray:
        r"""Co-latitude :math:`\theta` of each ring."""

    @property
    @abstractmethod
    def includes_north_pole(self) -> bool:
        r"""Whether the first ring is the north pole :math:`\theta = 0`."""

    @property
    @abstractmethod
    def includes_south_pole(self) -> bool:
        r"""Whether the last ring is the south pole :math:`\theta = \pi`."""

    @property
    @abstractmethod
    def is_equiangular(self) -> bool:
        r"""Whether the rings are equally spaced in :math:`\theta`."""

    @property
    @abstractmethod
    def uses_periodic_extension(self) -> bool:
        """Whether :meth:`periodically_extend` changes the rings."""

    @property
    @abstractmethod
    def nyquist_offset(self) -> int:
        """Index of the first usable longitudinal mode, ``m = 1 - L``, in ``ftm``."""

    @property
    @abstractmethod
    def f_shape(self) -> tuple[int, ...]:
        """Shape of a signal ``f`` on this sampling."""

    def ftm_shape(self, L: int) -> tuple[int, int]:
        """
        Shape of ``ftm``, the longitudinal Fourier coefficients of each ring. The mode
        ``m`` is in column ``nyquist_offset + L - 1 + m``.
        """
        return self.n_theta, self.nyquist_offset + 2 * L - 1

    @abstractmethod
    def quadrature_weights(self, L: int) -> jax.Array:
        r"""
        Weight of the samples of each ring, for integration over :math:`\theta` and
        :math:`\phi`.
        """

    def periodically_extend(
        self, f: jax.Array, spin: int
    ) -> tuple[jax.Array, "AbstractSampling"]:
        """
        Resample a signal on the rings used by the quadrature of the forward transform.

        Args:
            f: Signal of shape :attr:`f_shape`.
            spin: Harmonic spin.

        Returns:
            The new signal and its sampling. Samplings that do not use the periodic
            extension return ``f`` and themselves.

        """
        return f, self

    @abstractmethod
    def longitudinal_fft(
        self,
        f: jax.Array,
        L: int,
        reality: bool = False,
        method: SHTMethod = SHTMethod.JAX,
    ) -> jax.Array:
        """
        Longitudinal Fourier coefficients of a signal.

        Args:
            f: Signal of shape :attr:`f_shape`.
            L: Harmonic band-limit.
            reality: Whether the signal is real. If so, only the modes ``m >= 0`` of the
                result are defined.
            method: Method of the FFT.

        Returns:
            Array of shape :meth:`ftm_shape`.

        """

    @abstractmethod
    def longitudinal_ifft(
        self,
        ftm: jax.Array,
        L: int,
        reality: bool = False,
        method: SHTMethod = SHTMethod.JAX,
    ) -> jax.Array:
        """
        Signal with the given longitudinal Fourier coefficients.

        Args:
            ftm: Array of shape :meth:`ftm_shape`, with all its modes.
            L: Harmonic band-limit.
            reality: Whether the signal is real.
            method: Method of the FFT.

        Returns:
            Signal of shape :attr:`f_shape`.

        """


class AbstractFullSampling(AbstractSampling):
    r"""
    Sampling with the same number of longitudes on every ring.

    Attributes:
        n_phi: Number of longitudes, at least :math:`2L - 1` for a transform with
            band-limit :math:`L`.

    """

    n_phi: int
    nside: ClassVar[None] = None

    @property
    def phis(self) -> np.ndarray:
        r"""Longitudes :math:`\phi` of the samples of a ring."""
        return 2 * np.arange(self.n_phi) * np.pi / self.n_phi

    @property
    def nyquist_offset(self) -> int:
        """Offset used by the latitudinal step for this scheme, at any ``n_phi``."""
        # m_offset gives the same value at every band-limit
        return s2_samples.m_offset(self.n_theta, self.sampling)

    @property
    def f_shape(self) -> tuple[int, int]:
        """Rings by longitudes."""
        return self.n_theta, self.n_phi

    def longitudinal_fft(
        self,
        f: jax.Array,
        L: int,
        reality: bool = False,
        method: SHTMethod = SHTMethod.JAX,
    ) -> jax.Array:
        """See :meth:`AbstractSampling.longitudinal_fft`."""
        self._check_band_limit(L)
        if reality:
            modes = jnp.fft.rfft(jnp.real(f), axis=1)[:, :L]
            first_column = self.nyquist_offset + L - 1
        else:
            modes = jnp.fft.fft(f, axis=1)[:, jnp.arange(1 - L, L)]
            first_column = self.nyquist_offset
        ftm = jnp.zeros(self.ftm_shape(L), dtype=modes.dtype)
        return ftm.at[:, first_column:].set(modes)

    def longitudinal_ifft(
        self,
        ftm: jax.Array,
        L: int,
        reality: bool = False,
        method: SHTMethod = SHTMethod.JAX,
    ) -> jax.Array:
        """See :meth:`AbstractSampling.longitudinal_ifft`."""
        self._check_band_limit(L)
        if reality:
            modes = ftm[:, self.nyquist_offset + L - 1 :]
            return jnp.fft.irfft(modes, self.n_phi, axis=1, norm="forward")
        modes = jnp.zeros(self.f_shape, dtype=ftm.dtype)
        modes = modes.at[:, jnp.arange(1 - L, L)].set(ftm[:, self.nyquist_offset :])
        return jnp.fft.ifft(modes, axis=1, norm="forward")

    def _check_band_limit(self, L: int) -> None:
        if self.n_phi < 2 * L - 1:
            raise ValueError(
                f"Band-limit L={L} needs n_phi >= {2 * L - 1}, got n_phi={self.n_phi}."
            )


class AbstractReducedSampling(AbstractSampling):
    """Sampling with a number of longitudes that depends on the ring."""

    @property
    @abstractmethod
    def n_phi(self) -> np.ndarray:
        """Number of longitudes of each ring."""

    @property
    @abstractmethod
    def phis(self) -> list[np.ndarray]:
        r"""Longitudes :math:`\phi` of the samples of each ring."""
