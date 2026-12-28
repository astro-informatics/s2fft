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
class DriscollHealySampling(AbstractFullSampling):
    """
    Driscoll & Healy (DH), exact up to band-limit ``n_theta / 2``.

    Args:
        n_theta: Number of rings, even.
        n_phi: Number of longitudes.

    Raises:
        ValueError: ``n_theta`` is odd.

    """

    sampling: ClassVar[str] = "dh"
    n_theta: int
    n_phi: int
    includes_north_pole: ClassVar[bool] = False
    includes_south_pole: ClassVar[bool] = False
    is_equiangular: ClassVar[bool] = True
    uses_periodic_extension: ClassVar[bool] = False

    def __post_init__(self):
        """Check that DH weights exist for this number of rings."""
        if self.n_theta % 2 != 0:
            raise ValueError(f"DH sampling needs an even n_theta, got {self.n_theta}.")

    @property
    def thetas(self) -> jax.Array:
        r"""Co-latitudes :math:`\theta_t = (2t + 1) \pi / (2 n_\theta)`."""
        t = np.arange(self.n_theta)
        return jnp.asarray((2 * t + 1) * np.pi / (2 * self.n_theta))

    def quadrature_weights(self, L: int) -> jax.Array:
        """DH weights, from :func:`quadrature_jax.quad_weights_dh_theta_only`."""
        weights = quadrature_jax.quad_weights_dh_theta_only(self.n_theta // 2)
        return weights * 2 * jnp.pi / self.n_phi
