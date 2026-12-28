from dataclasses import dataclass
from functools import partial
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from s2fft.sampling.abstract_sampling import AbstractFullSampling
from s2fft.utils import quadrature_jax, resampling_jax


@partial(
    jax.tree_util.register_dataclass, data_fields=[], meta_fields=["n_theta", "n_phi"]
)
@dataclass(frozen=True, kw_only=True)
class MWSSSampling(AbstractFullSampling):
    """
    McEwen & Wiaux Symmetric Sampling (MWSS), exact up to band-limit ``n_theta - 1``.

    Args:
        n_theta: Number of rings.
        n_phi: Number of longitudes. The forward transform needs ``2 * (n_theta - 1)``.

    """

    sampling: ClassVar[str] = "mwss"
    n_theta: int
    n_phi: int
    includes_north_pole: ClassVar[bool] = True
    includes_south_pole: ClassVar[bool] = True
    is_equiangular: ClassVar[bool] = True
    uses_periodic_extension: ClassVar[bool] = True

    @property
    def thetas(self) -> jax.Array:
        r"""Co-latitudes :math:`\theta_t = t \pi / (n_\theta - 1)`."""
        return jnp.asarray(np.arange(self.n_theta) * np.pi / (self.n_theta - 1))

    def quadrature_weights(self, L: int) -> jax.Array:
        """MWSS weights, from :func:`quadrature_jax.quad_weights_mwss_theta_only`."""
        weights = quadrature_jax.quad_weights_mwss_theta_only(self.n_theta - 1)
        return weights * 2 * jnp.pi / self.n_phi

    def periodically_extend(
        self, f: jax.Array, spin: int
    ) -> tuple[jax.Array, "MWSSSampling"]:
        """Resample ``f`` on MWSS rings with half the spacing."""
        L = self.n_theta - 1
        if self.n_phi != 2 * L:
            raise ValueError(
                f"The forward MWSS transform needs n_phi={2 * L} for "
                f"n_theta={self.n_theta}, got n_phi={self.n_phi}."
            )
        extended = MWSSSampling(n_theta=2 * L + 1, n_phi=self.n_phi)
        return resampling_jax.upsample_by_two_mwss(f, L, spin), extended
