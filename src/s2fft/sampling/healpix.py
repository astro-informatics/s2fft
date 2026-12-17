from dataclasses import dataclass
from functools import partial
from typing import ClassVar

import jax
import jax.numpy as jnp

from s2fft.precompute_transforms import spherical as precompute_spherical
from s2fft.sampling import s2_samples
from s2fft.sampling.abstract_sampling import NOT_GIVEN, WrappedLegacySampling
from s2fft.sampling.alm import Alm
from s2fft.transforms import spherical, wigner
from s2fft.utils import quadrature_jax


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["thetas", "weights"],
    meta_fields=["L", "nside", "spin", "reality", "L_lower"],
)
@dataclass(frozen=True, kw_only=True)
class HealpixSampling(WrappedLegacySampling):
    """
    HEALPix: ``sampling="healpix"`` in the existing API.

    Each method makes the call of :class:`WrappedLegacySampling` with ``nside`` added.

    Args:
        nside (int): HEALPix Nside resolution parameter.

    """

    sampling: ClassVar[str] = "healpix"
    nside: int

    def __post_init__(self):
        """Compute thetas and weights from L when they were not given."""
        if self.thetas is NOT_GIVEN:
            object.__setattr__(
                self,
                "thetas",
                jnp.asarray(s2_samples.thetas(self.L, "healpix", self.nside)),
            )
        if self.weights is NOT_GIVEN:
            object.__setattr__(
                self,
                "weights",
                quadrature_jax.quad_weights(self.L, "healpix", self.nside),
            )

    @property
    def shape(self) -> tuple[int, ...]:
        """Shape of a signal on this sampling, :math:`(12 N_{side}^2,)`."""
        return s2_samples.f_shape(self.L, "healpix", self.nside)

    def forward_sht(self, f: jnp.ndarray, iter: int = 0, *, method: str = "jax") -> Alm:
        """
        Forward spin-spherical harmonic transform, via :func:`spherical.forward`, with
        ``iter`` iterations of iterative refinement. ``method`` is ``"jax"``, or
        ``"jax_cuda"`` for the HEALPix FFT of the s2fft CUDA plug-in.
        """
        if method not in ("jax", "jax_cuda"):
            raise ValueError(f"method must be 'jax' or 'jax_cuda', got {method!r}.")
        flm = spherical.forward(
            f,
            self.L,
            spin=self.spin,
            nside=self.nside,
            sampling="healpix",
            method=method,
            reality=self.reality,
            L_lower=self.L_lower,
            iter=iter,
        )
        return Alm(array=flm, L=self.L, spin=self.spin, reality=self.reality)

    def inverse_sht(self, alm: Alm, *, method: str = "jax") -> jnp.ndarray:
        """
        Inverse spin-spherical harmonic transform, via :func:`spherical.inverse`.
        ``method`` is ``"jax"``, or ``"jax_cuda"`` for the HEALPix FFT of the s2fft
        CUDA plug-in.
        """
        if method not in ("jax", "jax_cuda"):
            raise ValueError(f"method must be 'jax' or 'jax_cuda', got {method!r}.")
        return spherical.inverse(
            alm.array,
            self.L,
            spin=self.spin,
            nside=self.nside,
            sampling="healpix",
            method=method,
            reality=self.reality,
            L_lower=self.L_lower,
        )

    def forward_wigner(self, f: jnp.ndarray, N: int) -> jnp.ndarray:
        """Forward Wigner transform, via :func:`wigner.forward`."""
        return wigner.forward(
            f,
            self.L,
            N,
            nside=self.nside,
            sampling="healpix",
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
            nside=self.nside,
            sampling="healpix",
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
            sampling="healpix",
            reality=self.reality,
            method="jax",
            nside=self.nside,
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
            sampling="healpix",
            reality=self.reality,
            method="jax",
            nside=self.nside,
        )
