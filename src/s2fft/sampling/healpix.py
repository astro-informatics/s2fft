from dataclasses import dataclass
from functools import partial
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from s2fft.sampling import s2_samples
from s2fft.sampling.abstract_sampling import AbstractReducedSampling, SHTMethod
from s2fft.utils import healpix_ffts, quadrature_jax


@partial(jax.tree_util.register_dataclass, data_fields=[], meta_fields=["nside"])
@dataclass(frozen=True, kw_only=True)
class HealpixSampling(AbstractReducedSampling):
    """
    HEALPix, in ring order. The quadrature is approximate at every band-limit.

    Args:
        nside: HEALPix Nside resolution parameter.

    """

    sampling: ClassVar[str] = "healpix"
    nside: int
    includes_north_pole: ClassVar[bool] = False
    includes_south_pole: ClassVar[bool] = False
    is_equiangular: ClassVar[bool] = False
    uses_periodic_extension: ClassVar[bool] = False
    nyquist_offset: ClassVar[int] = 1

    @property
    def n_theta(self) -> int:
        r"""Number of rings, :math:`4 N_{side} - 1`."""
        return 4 * self.nside - 1

    @property
    def thetas(self) -> jax.Array:
        r"""Co-latitudes, from :func:`s2fft.sampling.s2_samples.thetas`."""
        return jnp.asarray(s2_samples.thetas(sampling="healpix", nside=self.nside))

    @property
    def n_phi(self) -> np.ndarray:
        """Number of longitudes of each ring."""
        rings = range(self.n_theta)
        return np.array([s2_samples.nphi_ring(t, self.nside) for t in rings])

    @property
    def phis(self) -> list[jax.Array]:
        """Longitudes of the samples of each ring."""
        rings = range(self.n_theta)
        return [jnp.asarray(s2_samples.phis_ring(t, self.nside)) for t in rings]

    @property
    def f_shape(self) -> tuple[int]:
        r"""Number of pixels, :math:`12 N_{side}^2`."""
        return (12 * self.nside**2,)

    def quadrature_weights(self, L: int) -> jax.Array:
        """Area of a pixel, from :func:`quadrature_jax.quad_weights_hp`."""
        return quadrature_jax.quad_weights_hp(self.nside)

    def longitudinal_fft(
        self,
        f: jax.Array,
        L: int,
        reality: bool = False,
        method: SHTMethod = SHTMethod.JAX,
    ) -> jax.Array:
        """HEALPix FFT, with the phase of the first longitude of each ring removed."""
        backend = "cuda" if method == SHTMethod.JAX_CUDA else "jax"
        ftm = healpix_ffts.healpix_fft(f, L, self.nside, backend, reality)
        phase_shifts = healpix_ffts.ring_phase_shifts_hp_jax(L, self.nside, True)
        return ftm.at[:, self.nyquist_offset :].multiply(phase_shifts)

    def longitudinal_ifft(
        self,
        ftm: jax.Array,
        L: int,
        reality: bool = False,
        method: SHTMethod = SHTMethod.JAX,
    ) -> jax.Array:
        """HEALPix inverse FFT, with the phase of the first longitude of each ring."""
        backend = "cuda" if method == SHTMethod.JAX_CUDA else "jax"
        phase_shifts = healpix_ffts.ring_phase_shifts_hp_jax(L, self.nside, False)
        ftm = ftm.at[:, self.nyquist_offset :].multiply(phase_shifts)
        f = healpix_ffts.healpix_ifft(ftm, L, self.nside, backend, reality)
        return jnp.real(f) if reality else f
