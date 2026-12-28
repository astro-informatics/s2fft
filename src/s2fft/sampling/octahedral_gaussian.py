from dataclasses import dataclass
from functools import partial
from typing import ClassVar

import jax

from s2fft.sampling.reduced_gaussian import ReducedGaussianSampling


@partial(jax.tree_util.register_dataclass, data_fields=[], meta_fields=["N"])
@dataclass(frozen=True, kw_only=True)
class OctahedralGaussianSampling(ReducedGaussianSampling):
    r"""
    Octahedral reduced Gaussian grid O\ :math:`N` of ECMWF, in ring order. Ring
    :math:`i = 1, \dots, N` from either pole has :math:`4i + 16` longitudes. The rest is
    the same as on the classic grids.

    Args:
        N: Number of rings between a pole and the equator.

    Raises:
        ValueError: ``N`` is below 1.

    """

    sampling: ClassVar[str] = "octahedral"
