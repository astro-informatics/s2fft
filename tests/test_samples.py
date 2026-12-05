from collections.abc import Callable

import jax.numpy as jnp
import numpy as np
import pytest

from s2fft.sampling import reindex
from s2fft.sampling import s2_samples as samples
from s2fft.sampling.reduced_gaussian_tables import CLASSIC_NPHI_NORTH

nside_to_test = [16, 32]


@pytest.fixture
def cached_healpy_angles_test_case(cached_test_case_wrapper: Callable) -> Callable:
    def generate_data(nside: int) -> dict[str, np.ndarray]:
        import healpy

        npix = healpy.nside2npix(nside)
        hp_angles = np.zeros((npix, 2))
        for i in range(npix):
            hp_angles[i] = healpy.pix2ang(nside, i)

        return {"hp_angles": hp_angles}

    return cached_test_case_wrapper(generate_data, "npz")


@pytest.fixture
def cached_ssht_samples_test_case(cached_test_case_wrapper: Callable) -> Callable:
    def generate_data(L: int, sampling: str) -> dict[str, np.ndarray]:
        import pyssht

        ntheta, nphi = pyssht.sample_shape(L, sampling.upper())
        thetas, phis = pyssht.sample_positions(L, sampling.upper())

        return {"ntheta": ntheta, "nphi": nphi, "thetas": thetas, "phis": phis}

    return cached_test_case_wrapper(generate_data, "npz")


@pytest.mark.parametrize("L", [15, 16])
def test_fast_reindexing_functions(L: int):
    flm = np.random.randn(L, 2 * L - 1) + 1j * np.random.randn(L, 2 * L - 1)
    flm_jax = jnp.array(flm)

    flm_1d = samples.flm_2d_to_1d(flm, L)
    flm_1d_jax = reindex.flm_2d_to_1d_fast(flm_jax, L)
    np.testing.assert_allclose(flm_1d, flm_1d_jax)

    flm_2d = samples.flm_1d_to_2d(flm_1d, L)
    flm_2d_jax = reindex.flm_1d_to_2d_fast(flm_1d_jax, L)
    np.testing.assert_allclose(flm_2d, flm_2d_jax)

    flm_hp = samples.flm_2d_to_hp(flm_2d, L)
    flm_hp_jax = reindex.flm_2d_to_hp_fast(flm_2d_jax, L)
    np.testing.assert_allclose(flm_hp, flm_hp_jax)

    flm_2d = samples.flm_hp_to_2d(flm_hp, L)
    flm_2d_jax = reindex.flm_hp_to_2d_fast(flm_hp_jax, L)
    np.testing.assert_allclose(flm_2d, flm_2d_jax)


@pytest.mark.parametrize("L", [15, 16])
@pytest.mark.parametrize("sampling", ["mw", "mwss", "dh", "gl"])
def test_samples_n_and_angles(
    cached_ssht_samples_test_case: Callable, L: int, sampling: str
):
    # Test ntheta and nphi
    ntheta = samples.ntheta(L, sampling)
    nphi = samples.nphi_equiang(L, sampling)
    ssht_data = cached_ssht_samples_test_case(L, sampling)
    assert (ntheta, nphi) == (ssht_data["ntheta"], ssht_data["nphi"])

    # Test thetas and phis
    if sampling.lower() == "gl":
        thetas = samples.thetas(L, sampling)
    else:
        t = np.arange(0, ntheta)
        thetas = samples.t2theta(t, L, sampling)
    p = np.arange(0, nphi)
    phis = samples.p2phi_equiang(L, p, sampling)
    np.testing.assert_allclose(thetas, ssht_data["thetas"], atol=1e-14)
    np.testing.assert_allclose(phis, ssht_data["phis"], atol=1e-14)

    # Test direct thetas and phis
    np.testing.assert_allclose(
        samples.thetas(L, sampling), ssht_data["thetas"], atol=1e-14
    )
    np.testing.assert_allclose(
        samples.phis_equiang(L, sampling), ssht_data["phis"], atol=1e-14
    )


@pytest.mark.parametrize("ind", [15, 16])
def test_samples_index_conversion(ind: int):
    (el, m) = samples.ind2elm(ind)

    ind_check = samples.elm2ind(el, m)

    assert ind == ind_check


@pytest.mark.parametrize("L", [15, 16])
def test_samples_ncoeff(L: int):
    n = 0
    for el in range(0, L):
        for _ in range(-el, el + 1):
            n += 1

    assert samples.ncoeff(L) == pytest.approx(n)


@pytest.mark.parametrize("nside", nside_to_test)
def test_samples_n_and_angles_hp(cached_healpy_angles_test_case: Callable, nside: int):
    ntheta = samples.ntheta(L=0, sampling="healpix", nside=nside)
    assert ntheta == 4 * nside - 1

    healpy_data = cached_healpy_angles_test_case(nside)

    s2f_hp_angles = np.zeros((12 * nside**2, 2))
    thetas = samples.thetas(L=0, sampling="healpix", nside=nside)
    entry = 0
    for ring in range(ntheta):
        phis = samples.phis_ring(ring, nside)
        s2f_hp_angles[entry : entry + len(phis), 0] = thetas[ring]
        s2f_hp_angles[entry : entry + len(phis), 1] = phis
        entry += len(phis)

    np.testing.assert_allclose(s2f_hp_angles, healpy_data["hp_angles"], atol=1e-14)


@pytest.mark.parametrize("nside", nside_to_test)
def test_hp_ang2pix(cached_healpy_angles_test_case: Callable, nside: int):
    healpy_data = cached_healpy_angles_test_case(nside)
    for i in range(12 * nside**2):
        theta, phi = healpy_data["hp_angles"][i]
        j = samples.hp_ang2pix(nside, theta, phi)
        assert i == j


def test_samples_exceptions():
    L = 10

    with pytest.raises(ValueError):
        samples.phis_equiang(L, sampling="healpix")

    with pytest.raises(ValueError):
        samples.phis_equiang(L, sampling="foo")

    with pytest.raises(ValueError):
        samples.ntheta(L, sampling="healpix")

    with pytest.raises(ValueError):
        samples.ntheta(sampling="mw")

    with pytest.raises(ValueError):
        samples.ntheta(L, sampling="foo")

    with pytest.raises(ValueError):
        samples.ntheta_extension(L, sampling="foo")

    with pytest.raises(ValueError):
        samples.nphi_equiang(L, sampling="healpix")

    with pytest.raises(ValueError):
        samples.nphi_equiang(L, sampling="foo")

    with pytest.raises(ValueError):
        samples.nphi_ring(-1, nside=2)

    with pytest.raises(ValueError):
        samples.t2theta(t=0, L=L, sampling="healpix")

    with pytest.raises(ValueError):
        samples.t2theta(t=0, L=L, sampling="foo")

    with pytest.raises(ValueError):
        samples.t2theta(t=0, sampling="mw")

    with pytest.raises(ValueError, match="L >= 1"):
        samples.ntheta(0, sampling="mw")


@pytest.mark.parametrize("L", [0, 1])
def test_cc_with_invalid_L_raises_error(L):
    with pytest.raises(ValueError, match="(L >= 1)|(at least L=2)"):
        samples.ntheta(L, sampling="cc")
    with pytest.raises(ValueError, match="(L >= 1)|(at least L=2)"):
        samples.thetas(L, sampling="cc")


@pytest.mark.parametrize("n_gauss", [1, 8, 1280])
def test_samples_octahedral(n_gauss: int):
    # On the octahedral grid O_N, ring i = 1, ..., N from either pole has 4i + 16
    # samples (ectrans, parse_grid in src/programs/ectrans-benchmark.F90), so the grid
    # has 4N^2 + 36N samples
    nphi = samples.nphi_reduced_gaussian("octahedral", n_gauss)
    np.testing.assert_array_equal(nphi[:n_gauss], 4 * np.arange(1, n_gauss + 1) + 16)
    np.testing.assert_array_equal(nphi, nphi[::-1])
    assert samples.f_shape(8, "octahedral", n_gauss=n_gauss) == (
        4 * n_gauss**2 + 36 * n_gauss,
    )


def test_samples_reduced_gaussian_n320():
    # ECMWF's classic reduced Gaussian grid N320, the grid of ERA5, has 542,080 samples
    # on 640 rings, from 18 samples on the rings next to the poles to 1280 on the rings
    # next to the equator
    nphi = samples.nphi_reduced_gaussian("reduced_gaussian", 320)
    assert nphi.size == 640
    assert nphi.sum() == 542_080
    assert nphi[0] == nphi[-1] == 18
    assert nphi[319] == nphi[320] == 1280
    np.testing.assert_array_equal(nphi, nphi[::-1])
    assert np.all(np.diff(nphi[:320]) >= 0)
    assert samples.f_shape(8, "reduced_gaussian", n_gauss=320) == (542_080,)


@pytest.mark.parametrize("n_gauss", sorted(CLASSIC_NPHI_NORTH))
def test_samples_reduced_gaussian_classic_tables(n_gauss: int):
    # Each classic grid lists N ring sizes from the pole to the equator, products of 2, 3
    # and 5 that never decrease towards the equator, with 4N on the ring at the equator
    north = np.array(CLASSIC_NPHI_NORTH[n_gauss])
    products = {
        2**a * 3**b * 5**c for a in range(14) for b in range(9) for c in range(6)
    }
    assert north.size == n_gauss
    assert north[-1] == 4 * n_gauss
    assert np.all(np.diff(north) >= 0)
    assert set(north.tolist()) <= products
    np.testing.assert_array_equal(
        samples.nphi_reduced_gaussian("reduced_gaussian", n_gauss),
        np.concatenate((north, north[::-1])),
    )


@pytest.mark.parametrize(
    "sampling, n_gauss", [("octahedral", 8), ("reduced_gaussian", 320)]
)
def test_samples_n_and_angles_reduced_gaussian(sampling: str, n_gauss: int):
    # The rings are the 2N rings of GL sampling, and the first sample of every ring is
    # at phi = 0
    L = 8
    assert samples.ntheta(L, sampling, n_gauss=n_gauss) == 2 * n_gauss
    np.testing.assert_array_equal(
        samples.thetas(L, sampling, n_gauss=n_gauss), samples.thetas(2 * n_gauss, "gl")
    )
    nphi = samples.nphi_reduced_gaussian(sampling, n_gauss)
    for t in (0, n_gauss - 1, n_gauss, 2 * n_gauss - 1):
        phis = samples.phis_ring_reduced_gaussian(t, sampling, n_gauss)
        assert phis.size == nphi[t]
        assert phis[0] == 0
        np.testing.assert_allclose(np.diff(phis), 2 * np.pi / nphi[t], rtol=1e-12)


@pytest.mark.parametrize(
    "sampling, n_gauss, L",
    [
        ("octahedral", 4, 8),
        ("octahedral", 8, 8),
        ("octahedral", 8, 10),
        ("octahedral", 8, 11),
        ("octahedral", 8, 16),
        ("octahedral", 16, 16),
        ("reduced_gaussian", 320, 320),
        ("reduced_gaussian", 320, 426),
        ("reduced_gaussian", 320, 640),
    ],
)
def test_m_max_reduced_gaussian(sampling: str, n_gauss: int, L: int):
    # The cut-off of ectrans is symmetric about the equator, never decreases from a pole
    # to the equator, stays at most L - 1 and below the Nyquist order of each ring, and
    # on a linear grid (L >= 2N) is exactly min(L - 1, (nphi - 1) // 2)
    nphi = samples.nphi_reduced_gaussian(sampling, n_gauss)
    m_max = samples.m_max_reduced_gaussian(L, sampling, n_gauss)
    np.testing.assert_array_equal(m_max, m_max[::-1])
    assert np.all(np.diff(m_max[:n_gauss]) >= 0)
    assert np.all(m_max <= np.minimum(L - 1, (nphi - 1) // 2))
    if L >= 2 * n_gauss:
        np.testing.assert_array_equal(m_max, np.minimum(L - 1, (nphi - 1) // 2))


def test_samples_reduced_gaussian_exceptions():
    with pytest.raises(ValueError):
        samples.nphi_reduced_gaussian("reduced_gaussian", 100)

    with pytest.raises(ValueError):
        samples.nphi_reduced_gaussian("octahedral", 0)

    with pytest.raises(ValueError):
        samples.ntheta(8, sampling="octahedral")

    with pytest.raises(ValueError):
        samples.f_shape(8, sampling="reduced_gaussian")
