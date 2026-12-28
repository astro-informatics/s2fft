from dataclasses import dataclass
from functools import partial
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np

from s2fft.sampling.abstract_sampling import AbstractFullSampling
from s2fft.utils import quadrature_jax


@partial(
    jax.tree_util.register_dataclass, data_fields=[], meta_fields=["n_theta", "n_phi"]
)
@dataclass(frozen=True, kw_only=True)
class GaussLegendreSampling(AbstractFullSampling):
    """
    Gauss-Legendre (GL), exact up to band-limit ``n_theta``.

    Args:
        n_theta: Number of rings.
        n_phi: Number of longitudes.

    """

    sampling: ClassVar[str] = "gl"
    n_theta: int
    n_phi: int
    includes_north_pole: ClassVar[bool] = False
    includes_south_pole: ClassVar[bool] = False
    is_equiangular: ClassVar[bool] = False
    uses_periodic_extension: ClassVar[bool] = False

    @property
    def thetas(self) -> jax.Array:
        r"""Co-latitudes with :math:`\cos \theta_t` the roots of a Legendre polynomial."""
        nodes, _ = np.polynomial.legendre.leggauss(self.n_theta)
        return jnp.asarray(np.flip(np.arccos(nodes)))

    def quadrature_weights(self, L: int) -> jax.Array:
        """GL weights, from :func:`quadrature_jax.quad_weights_gl_theta_only`."""
        weights = quadrature_jax.quad_weights_gl_theta_only(self.n_theta)
        return weights * 2 * jnp.pi / self.n_phi
