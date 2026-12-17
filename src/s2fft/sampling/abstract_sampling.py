from abc import ABC, abstractmethod
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from s2fft.precompute_transforms import spherical as precompute_spherical
from s2fft.sampling import s2_samples
from s2fft.sampling.alm import Alm
from s2fft.transforms import spherical, wigner
from s2fft.utils import quadrature_jax

# Default of the thetas and weights fields, meaning "compute them from L". JAX rebuilds
# pytrees with stand-in leaves (tracers, None, placeholder objects), so __post_init__
# computes the fields only when it sees this marker, never on any other value.
NOT_GIVEN = object()


@dataclass(frozen=True, kw_only=True)
class AbstractSampling(ABC):
    r"""
    Sampling scheme on the sphere, as a JAX pytree.

    The data fields are the arrays ``thetas`` and ``weights``. The meta fields
    (``L``, ``spin``, ``reality``, ``L_lower``) are static: they are part of the treedef,
    so a new value retraces a jitted function.

    The methods call the existing transforms (:mod:`s2fft.transforms.spherical`,
    :mod:`s2fft.transforms.wigner`, :mod:`s2fft.precompute_transforms.spherical`) with
    ``method="jax"`` and the ``sampling`` string of the subclass. Those transforms
    compute their own grid, so they do not read the ``thetas`` and ``weights`` fields.

    Args:
        L: Harmonic band-limit.
        spin: Harmonic spin.
        reality: Whether the signal on the sphere is real.
        L_lower: Harmonic lower-bound.
        thetas: :math:`\theta` samples. Computed from ``L`` with
            :func:`s2fft.sampling.s2_samples.thetas` when not given.
        weights: Quadrature weights per :math:`\theta` ring.
            Computed from ``L`` with :func:`s2fft.utils.quadrature_jax.quad_weights`
            when not given.
    """

    L: int
    spin: int = 0
    reality: bool = False
    L_lower: int = 0
    thetas: jax.Array = NOT_GIVEN
    weights: jax.Array = NOT_GIVEN

    @property
    @abstractmethod
    def shape(self) -> tuple[int, ...]:
        """Shape of a signal on this sampling."""

    @abstractmethod
    def forward_sht(self, f: jnp.ndarray, *, method: str = "jax") -> Alm:
        """Forward spin-spherical harmonic transform."""

    @abstractmethod
    def inverse_sht(self, alm: Alm, *, method: str = "jax") -> jnp.ndarray:
        """Inverse spin-spherical harmonic transform."""

    def forward_cl(self, f: jnp.ndarray) -> jnp.ndarray:
        """Angular power spectrum of a signal, ``forward_sht(f).cl()``."""
        return self.forward_sht(f).cl()

    @abstractmethod
    def forward_wigner(self, f: jnp.ndarray, N: int) -> jnp.ndarray:
        """Forward Wigner transform."""

    @abstractmethod
    def inverse_wigner(self, flmn: jnp.ndarray, N: int) -> jnp.ndarray:
        """Inverse Wigner transform."""

    @abstractmethod
    def forward_precompute(
        self, f: jnp.ndarray, kernel: jnp.ndarray | None = None
    ) -> Alm:
        """Forward transform with a precomputed kernel."""

    @abstractmethod
    def inverse_precompute(
        self, alm: Alm, kernel: jnp.ndarray | None = None
    ) -> jnp.ndarray:
        """Inverse transform with a precomputed kernel."""


class WrappedLegacySampling(AbstractSampling):
    """Sampling scheme defined by wrapping legacy sampling code.

    This class will be removed when the s2FFT refactor is completed.
    """

    @property
    @abstractmethod
    def sampling(self) -> str:
        """Sampling string of the existing API, e.g. ``"gl"``."""

    def __post_init__(self):
        """Compute thetas and weights from L when they were not given."""
        if self.thetas is NOT_GIVEN:
            object.__setattr__(
                self, "thetas", jnp.asarray(s2_samples.thetas(self.L, self.sampling))
            )
        if self.weights is NOT_GIVEN:
            object.__setattr__(
                self, "weights", quadrature_jax.quad_weights(self.L, self.sampling)
            )

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of a signal on this sampling."""
        return s2_samples.f_shape(self.L, self.sampling)

    def forward_sht(self, f: jnp.ndarray, *, method: str = "jax") -> Alm:
        """
        Forward spin-spherical harmonic transform, via :func:`spherical.forward`.
        ``method`` is ``"jax"`` or ``"jax_cuda"``. The latter changes only the HEALPix
        FFT, so for an equiangular sampling it gives the result of ``"jax"``.
        """
        if method not in ("jax", "jax_cuda"):
            raise ValueError(f"method must be 'jax' or 'jax_cuda', got {method!r}.")
        flm = spherical.forward(
            f,
            self.L,
            spin=self.spin,
            sampling=self.sampling,
            method=method,
            reality=self.reality,
            L_lower=self.L_lower,
        )
        return Alm(array=flm, L=self.L, spin=self.spin, reality=self.reality)

    def inverse_sht(self, alm: Alm, *, method: str = "jax") -> jnp.ndarray:
        """
        Inverse spin-spherical harmonic transform, via :func:`spherical.inverse`.
        ``method`` is ``"jax"`` or ``"jax_cuda"``, as in :meth:`forward_sht`.
        """
        if method not in ("jax", "jax_cuda"):
            raise ValueError(f"method must be 'jax' or 'jax_cuda', got {method!r}.")
        return spherical.inverse(
            alm.array,
            self.L,
            spin=self.spin,
            sampling=self.sampling,
            method=method,
            reality=self.reality,
            L_lower=self.L_lower,
        )

    def forward_cl(self, f: jnp.ndarray) -> jnp.ndarray:
        """Angular power spectrum of a signal, ``forward_sht(f).cl()``."""
        return self.forward_sht(f).cl()

    def forward_wigner(self, f: jnp.ndarray, N: int) -> jnp.ndarray:
        """Forward Wigner transform, via :func:`wigner.forward`."""
        return wigner.forward(
            f,
            self.L,
            N,
            sampling=self.sampling,
            method="jax",
            reality=self.reality,
            L_lower=self.L_lower,
        )

    def inverse_wigner(self, flmn: jnp.ndarray, N: int) -> jnp.ndarray:
        """Inverse Wigner transform, via :func:`wigner.inverse`."""
        return wigner.inverse(
            flmn,
            self.L,
            N,
            sampling=self.sampling,
            method="jax",
            reality=self.reality,
            L_lower=self.L_lower,
        )

    def forward_precompute(
        self, f: jnp.ndarray, kernel: jnp.ndarray | None = None
    ) -> Alm:
        """
        Forward transform with a precomputed kernel, via
        :func:`s2fft.precompute_transforms.spherical.forward`. The kernel is built
        when not given. ``L_lower`` is not used: the precompute transforms take none.
        """
        flm = precompute_spherical.forward(
            f,
            self.L,
            spin=self.spin,
            kernel=kernel,
            sampling=self.sampling,
            reality=self.reality,
            method="jax",
        )
        return Alm(array=flm, L=self.L, spin=self.spin, reality=self.reality)

    def inverse_precompute(
        self, alm: Alm, kernel: jnp.ndarray | None = None
    ) -> jnp.ndarray:
        """
        Inverse transform with a precomputed kernel, via
        :func:`s2fft.precompute_transforms.spherical.inverse`. The kernel is built
        when not given. ``L_lower`` is not used: the precompute transforms take none.
        """
        return precompute_spherical.inverse(
            alm.array,
            self.L,
            spin=self.spin,
            kernel=kernel,
            sampling=self.sampling,
            reality=self.reality,
            method="jax",
        )
