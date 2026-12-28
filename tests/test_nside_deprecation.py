import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import s2fft
from s2fft.sampling import s2_samples as samples
from s2fft.transforms import _ftm_flm_primitive as ftm_flm_prim
from s2fft.transforms import otf_recursions as otf

jax.config.update("jax_enable_x64", True)

NSIDE = 4
L = 2 * NSIDE


def _nside_deprecations(record: list) -> list:
    return [
        w
        for w in record
        if issubclass(w.category, DeprecationWarning)
        and "nside argument is deprecated" in str(w.message)
    ]


def _calls() -> dict:
    """Calls of each function that accepts nside and does not use it, given nside."""
    rng = np.random.default_rng(0)
    flm = jnp.asarray(rng.standard_normal(samples.flm_shape(L)) + 0j)
    ftm = jnp.asarray(rng.standard_normal(samples.ftm_shape(L, "healpix", NSIDE)) + 0j)
    beta = jnp.asarray(samples.thetas(L, "healpix", NSIDE))
    return {
        "inverse_latitudinal_step_jax": lambda nside: otf.inverse_latitudinal_step_jax(
            flm, beta, L, 0, nside, "healpix"
        ),
        "forward_latitudinal_step": lambda nside: otf.forward_latitudinal_step(
            np.asarray(ftm), np.asarray(beta), L, 0, nside, "healpix"
        ),
        "forward_latitudinal_step_jax": lambda nside: otf.forward_latitudinal_step_jax(
            ftm, beta, L, 0, nside, "healpix"
        ),
        "flm_to_ftm": lambda nside: ftm_flm_prim.flm_to_ftm(
            flm,
            beta,
            L=L,
            spin=0,
            nside=nside,
            sampling="healpix",
            reality=False,
            L_lower=0,
        ),
        "ftm_to_flm": lambda nside: ftm_flm_prim.ftm_to_flm(
            ftm,
            beta,
            L=L,
            spin=0,
            nside=nside,
            sampling="healpix",
            reality=False,
            L_lower=0,
        ),
    }


@pytest.mark.parametrize("name", list(_calls()))
def test_nside_warns_and_is_ignored(name: str):
    # Exactly one warning for each call, attributed to the caller
    call = _calls()[name]
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = call(NSIDE)
    deprecations = _nside_deprecations(record)
    assert len(deprecations) == 1
    assert deprecations[0].filename == __file__
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        expected = call(None)
    assert not _nside_deprecations(record)
    np.testing.assert_array_equal(result, expected)


def test_healpix_transforms_do_not_warn():
    # The transforms use nside for their FFTs and do not pass it to the latitudinal steps.
    # The jitted ones only call these steps while they are traced, so clear the caches
    jax.clear_caches()
    sampling = s2fft.HealpixSampling(nside=NSIDE)
    f = np.random.default_rng(0).standard_normal(sampling.f_shape)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        for method in ("numpy", "jax"):
            flm = s2fft.forward(f, L, 0, NSIDE, "healpix", method)
            s2fft.inverse(flm, L, 0, NSIDE, "healpix", method)
        flm = s2fft.sht.forward(f, L, sampling)
        s2fft.sht.inverse(flm, L, sampling)
    assert not _nside_deprecations(record)
