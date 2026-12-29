from s2fft.sampling import s2_samples
from s2fft.sampling.abstract_sampling import AbstractSampling
from s2fft.sampling.clenshaw_curtis import ClenshawCurtisSampling
from s2fft.sampling.driscoll_healy import DriscollHealySampling
from s2fft.sampling.fejer2 import Fejer2Sampling
from s2fft.sampling.gauss_legendre import GaussLegendreSampling
from s2fft.sampling.healpix import HealpixSampling
from s2fft.sampling.mw import MWSampling
from s2fft.sampling.mwss import MWSSSampling

FULL_SAMPLINGS = {
    "mw": MWSampling,
    "mwss": MWSSSampling,
    "dh": DriscollHealySampling,
    "gl": GaussLegendreSampling,
    "cc": ClenshawCurtisSampling,
    "f2": Fejer2Sampling,
}


def sampling_scheme_with_default_dimensions(
    sampling: str, L: int, nside: int | None = None
) -> AbstractSampling:
    """
    Sampling of a scheme given by its name, with the dimensions of the string based API.

    Args:
        sampling: Name in {"mw", "mwss", "dh", "gl", "healpix", "cc", "f2"}.
        L: Harmonic band-limit. Not used for HEALPix.
        nside: HEALPix Nside resolution parameter. Only required if sampling="healpix".

    Raises:
        ValueError: Sampling scheme not supported.

    Returns:
        Sampling object.

    """
    n_theta = s2_samples.ntheta(L, sampling, nside)
    if sampling.lower() == "healpix":
        return HealpixSampling(nside=nside)
    n_phi = s2_samples.nphi_equiang(L, sampling)
    return FULL_SAMPLINGS[sampling.lower()](n_theta=n_theta, n_phi=n_phi)
