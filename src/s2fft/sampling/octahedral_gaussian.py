from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp

from s2fft.sampling.abstract_sampling import WrappedLegacySampling
from s2fft.sampling.alm import Alm

NOT_IMPLEMENTED = "Octahedral Gaussian sampling is not implemented yet (#434)."


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["thetas", "weights"],
    meta_fields=["L", "N", "spin", "reality", "L_lower"],
)
@dataclass(frozen=True, kw_only=True)
class OctahedralGaussianSampling(WrappedLegacySampling):
    """
    Octahedral Gaussian sampling (#434). Not implemented: every
    method raises NotImplementedError, construction included.

    O_N: ring i from the pole has 4i+16 points.

    Args:
        N (int): Resolution number of the grid, the N of O_N.

    """

    N: int

    @property
    def sampling(self) -> str:
        """Not implemented (#434)."""
        raise NotImplementedError(NOT_IMPLEMENTED)

    def __post_init__(self):
        """Not implemented (#434)."""
        raise NotImplementedError(NOT_IMPLEMENTED)

    @property
    def shape(self) -> tuple[int, ...]:
        """Not implemented (#434)."""
        raise NotImplementedError(NOT_IMPLEMENTED)

    def forward_sht(self, f: jnp.ndarray, *, method: str = "jax") -> Alm:
        """Not implemented (#434)."""
        raise NotImplementedError(NOT_IMPLEMENTED)

    def inverse_sht(self, alm: Alm, *, method: str = "jax") -> jnp.ndarray:
        """Not implemented (#434)."""
        raise NotImplementedError(NOT_IMPLEMENTED)

    def forward_cl(self, f: jnp.ndarray) -> jnp.ndarray:
        """Not implemented (#434)."""
        raise NotImplementedError(NOT_IMPLEMENTED)

    def forward_wigner(self, f: jnp.ndarray, N: int) -> jnp.ndarray:
        """Not implemented (#434)."""
        raise NotImplementedError(NOT_IMPLEMENTED)

    def inverse_wigner(self, flmn: jnp.ndarray, N: int) -> jnp.ndarray:
        """Not implemented (#434)."""
        raise NotImplementedError(NOT_IMPLEMENTED)

    def forward_precompute(
        self, f: jnp.ndarray, kernel: jnp.ndarray | None = None
    ) -> Alm:
        """Not implemented (#434)."""
        raise NotImplementedError(NOT_IMPLEMENTED)

    def inverse_precompute(
        self, alm: Alm, kernel: jnp.ndarray | None = None
    ) -> jnp.ndarray:
        """Not implemented (#434)."""
        raise NotImplementedError(NOT_IMPLEMENTED)
