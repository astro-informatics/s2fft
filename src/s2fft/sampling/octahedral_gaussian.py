from dataclasses import dataclass
from functools import partial

import jax

from s2fft.sampling.abstract_sampling import AbstractReducedSampling


@partial(jax.tree_util.register_dataclass, data_fields=[], meta_fields=["N"])
@dataclass(frozen=True, kw_only=True)
class OctahedralGaussianSampling(AbstractReducedSampling):
    """
    Octahedral Gaussian sampling (#434). Not implemented: the construction raises
    NotImplementedError.

    O_N: ring i from the pole has 4i+16 points.

    Args:
        N: Resolution number of the grid, the N of O_N.

    """

    N: int

    def __new__(cls, *, N: int) -> "OctahedralGaussianSampling":
        """Not implemented (#434)."""
        raise NotImplementedError(
            "Octahedral Gaussian sampling is not implemented yet (#434)."
        )
