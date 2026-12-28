from dataclasses import dataclass
from functools import partial
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from s2fft.sampling.abstract_sampling import AbstractFullSampling
from s2fft.sampling.mwss import MWSSSampling
from s2fft.utils import quadrature_jax, resampling_jax


@partial(
    jax.tree_util.register_dataclass, data_fields=[], meta_fields=["n_theta", "n_phi"]
)
@dataclass(frozen=True, kw_only=True)
class MWSampling(AbstractFullSampling):
    """
    McEwen & Wiaux (MW), exact up to band-limit ``n_theta``.

    Args:
        n_theta: Number of rings.
        n_phi: Number of longitudes. The forward transform needs ``2 * n_theta - 1``.

    """

    sampling: ClassVar[str] = "mw"
    n_theta: int
    n_phi: int
    includes_north_pole: ClassVar[bool] = False
    includes_south_pole: ClassVar[bool] = True
    is_equiangular: ClassVar[bool] = True
    uses_periodic_extension: ClassVar[bool] = True

    @property
    def thetas(self) -> jax.Array:
        r"""Co-latitudes :math:`\theta_t = (2t + 1) \pi / (2 n_\theta - 1)`."""
        t = np.arange(self.n_theta)
        return jnp.asarray((2 * t + 1) * np.pi / (2 * self.n_theta - 1))

    def quadrature_weights(self, L: int) -> jax.Array:
        """MW weights, from :func:`quadrature_jax.quad_weights_mw_theta_only`."""
        weights = quadrature_jax.quad_weights_mw_theta_only(self.n_theta)
        return weights * 2 * jnp.pi / self.n_phi

    def periodically_extend(
        self, f: jax.Array, spin: int
    ) -> tuple[jax.Array, MWSSSampling]:
        """Resample ``f`` on the MWSS sampling, then on rings with half the spacing."""
        L = self.n_theta
        if self.n_phi != 2 * L - 1:
            raise ValueError(
                f"The forward MW transform needs n_phi={2 * L - 1} for "
                f"n_theta={self.n_theta}, got n_phi={self.n_phi}."
            )
        mwss = MWSSSampling(n_theta=L + 1, n_phi=2 * L)
        return mwss.periodically_extend(resampling_jax.mw_to_mwss(f, L, spin), spin)
