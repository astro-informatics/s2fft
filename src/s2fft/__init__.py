import logging

import jax

from .recursions.price_mcewen import (
    generate_precomputes,
    generate_precomputes_jax,
    generate_precomputes_wigner,
    generate_precomputes_wigner_jax,
)
from .sampling.abstract_sampling import AbstractSampling, SHTMethod
from .sampling.alm import Alm, AlmLayout
from .sampling.clenshaw_curtis import ClenshawCurtisSampling
from .sampling.driscoll_healy import DriscollHealySampling
from .sampling.fejer2 import Fejer2Sampling
from .sampling.gauss_legendre import GaussLegendreSampling
from .sampling.healpix import HealpixSampling
from .sampling.mw import MWSampling
from .sampling.mwss import MWSSSampling
from .sampling.octahedral_gaussian import OctahedralGaussianSampling
from .sampling.reduced_gaussian import ReducedGaussianSampling
from .sampling.schemes import sampling_scheme_with_default_dimensions
from .transforms import sht, wigner
from .transforms.spherical import (
    forward,
    forward_jax,
    forward_numpy,
    inverse,
    inverse_jax,
    inverse_numpy,
)
from .utils.rotation import generate_rotate_dls, rotate_flms

if jax.config.read("jax_enable_x64") is False:
    logger = logging.getLogger("s2fft")
    logger.warning(
        "JAX is not using 64-bit precision. This will dramatically affect numerical precision at even moderate L."
    )
