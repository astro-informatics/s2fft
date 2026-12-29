from dataclasses import dataclass
from functools import partial

import jax

from s2fft.sampling.abstract_sampling import AbstractReducedSampling


@partial(jax.tree_util.register_dataclass, data_fields=[], meta_fields=["N"])
@dataclass(frozen=True, kw_only=True)
class ReducedGaussianSampling(AbstractReducedSampling):
    """
    Reduced Gaussian sampling (#434). Not implemented: the construction raises
    NotImplementedError.

    N_N: ring sizes from a stored table; step 1a keeps m <= NMEN_t.

    Args:
        N: Resolution number of the grid, the N of N_N.

    """

    N: int

    def __new__(cls, *, N: int) -> "ReducedGaussianSampling":
        """Not implemented (#434)."""
        raise NotImplementedError(
            "Reduced Gaussian sampling is not implemented yet (#434)."
        )
