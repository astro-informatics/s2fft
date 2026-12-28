from dataclasses import dataclass
from functools import partial
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from s2fft.sampling import s2_samples
from s2fft.sampling.abstract_sampling import AbstractReducedSampling, SHTMethod
from s2fft.utils import quadrature_jax, ring_ffts


@partial(jax.tree_util.register_dataclass, data_fields=[], meta_fields=["N"])
@dataclass(frozen=True, kw_only=True)
class ReducedGaussianSampling(AbstractReducedSampling):
    r"""
    Classic reduced Gaussian grid N\ :math:`N` of ECMWF, in ring order. Ring :math:`t`
    keeps the orders :math:`|m| \leq` `m_max[t]` of
    :func:`s2fft.sampling.s2_samples.m_max_reduced_gaussian`. The transforms are exact
    when every ring keeps the orders up to :math:`L - 1`.

    Args:
        N: Number of rings between a pole and the equator, a key of
            :data:`s2fft.sampling.reduced_gaussian_tables.CLASSIC_NPHI_NORTH`.

    Raises:
        ValueError: ECMWF has no classic grid with this ``N``.

    """

    sampling: ClassVar[str] = "reduced_gaussian"
    N: int
    nside: ClassVar[None] = None
    includes_north_pole: ClassVar[bool] = False
    includes_south_pole: ClassVar[bool] = False
    is_equiangular: ClassVar[bool] = False
    uses_periodic_extension: ClassVar[bool] = False
    nyquist_offset: ClassVar[int] = 0

    def __post_init__(self):
        """Check that the grid exists, with the error of ``nphi_reduced_gaussian``."""
        s2_samples.nphi_reduced_gaussian(self.sampling, self.N)

    @property
    def n_theta(self) -> int:
        """Number of rings, :math:`2N`."""
        return 2 * self.N

    @property
    def thetas(self) -> np.ndarray:
        """Co-latitudes of the GL sampling with the same number of rings."""
        return s2_samples.thetas(self.n_theta, "gl")

    @property
    def n_phi(self) -> np.ndarray:
        """Number of longitudes of each ring."""
        return s2_samples.nphi_reduced_gaussian(self.sampling, self.N)

    @property
    def phis(self) -> list[np.ndarray]:
        """Longitudes of the samples of each ring, the first one at zero."""
        return [
            s2_samples.phis_ring_reduced_gaussian(t, self.sampling, self.N)
            for t in range(self.n_theta)
        ]

    @property
    def f_shape(self) -> tuple[int]:
        """Number of samples on all the rings."""
        return (int(self.n_phi.sum()),)

    def quadrature_weights(self, L: int) -> jax.Array:
        """GL weights, from :func:`quadrature_jax.quad_weights_reduced_gaussian`."""
        return quadrature_jax.quad_weights_reduced_gaussian(self.sampling, self.N)

    def longitudinal_fft(
        self,
        f: jax.Array,
        L: int,
        reality: bool = False,
        method: SHTMethod = SHTMethod.JAX,
    ) -> jax.Array:
        """FFT of each ring, from :func:`ring_ffts.reduced_gaussian_fft_jax`."""
        return ring_ffts.reduced_gaussian_fft_jax(f, L, self.sampling, self.N)

    def longitudinal_ifft(
        self,
        ftm: jax.Array,
        L: int,
        reality: bool = False,
        method: SHTMethod = SHTMethod.JAX,
    ) -> jax.Array:
        """Inverse FFT of each ring, from :func:`ring_ffts.reduced_gaussian_ifft_jax`."""
        f = ring_ffts.reduced_gaussian_ifft_jax(ftm, L, self.sampling, self.N)
        return jnp.real(f) if reality else f
