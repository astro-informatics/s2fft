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
class ClenshawCurtisSampling(AbstractFullSampling):
    """
    Clenshaw-Curtis (CC), exact up to band-limit ``(n_theta + 1) / 2``.

    Args:
        n_theta: Number of rings, odd.
        n_phi: Number of longitudes.

    Raises:
        ValueError: ``n_theta`` is even.

    """

    sampling: ClassVar[str] = "cc"
    n_theta: int
    n_phi: int
    includes_north_pole: ClassVar[bool] = True
    includes_south_pole: ClassVar[bool] = True
    is_equiangular: ClassVar[bool] = True
    uses_periodic_extension: ClassVar[bool] = False

    def __post_init__(self):
        """Check that CC weights exist for this number of rings."""
        if self.n_theta % 2 == 0:
            raise ValueError(f"CC sampling needs an odd n_theta, got {self.n_theta}.")

    @property
    def thetas(self) -> jax.Array:
        r"""Co-latitudes :math:`\theta_t = t \pi / (n_\theta - 1)`."""
        return jnp.asarray(np.arange(self.n_theta) * np.pi / (self.n_theta - 1))

    def quadrature_weights(self, L: int) -> jax.Array:
        """CC weights, from :func:`quadrature_jax.quad_weights_cc_theta_only`."""
        weights = quadrature_jax.quad_weights_cc_theta_only((self.n_theta + 1) // 2)
        return weights * 2 * jnp.pi / self.n_phi
