from dataclasses import dataclass
from functools import partial
from typing import ClassVar

import jax

from s2fft.sampling.abstract_sampling import WrappedLegacySampling


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["thetas", "weights"],
    meta_fields=["L", "spin", "reality", "L_lower"],
)
@dataclass(frozen=True, kw_only=True)
class Fejer2Sampling(WrappedLegacySampling):
    """Fejér's second rule (F2): ``sampling="f2"`` in the existing API."""

    sampling: ClassVar[str] = "f2"
