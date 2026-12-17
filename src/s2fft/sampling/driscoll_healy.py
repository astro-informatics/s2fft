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
class DriscollHealySampling(WrappedLegacySampling):
    """Driscoll & Healy (DH): ``sampling="dh"`` in the existing API."""

    sampling: ClassVar[str] = "dh"
