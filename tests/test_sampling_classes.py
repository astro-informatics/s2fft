import warnings
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

import s2fft
from s2fft.sampling import reindex, s2_samples
from s2fft.transforms import sht
from s2fft.utils import quadrature_jax, rotation
from s2fft.utils.iterative_refinement import forward_with_iterative_refinement

jax.config.update("jax_enable_x64", True)

L_to_test = [6, 7]
spin_to_test = [-2, 0, 1]
reality_to_test = [False, True]
sampling_to_test = [
    "mw",
    "mwss",
    "dh",
    "gl",
    "cc",
    "f2",
    "healpix",
    "octahedral",
    "reduced_gaussian",
]

# O16, and N16, the smallest classic grid. The other samplings do not use n_gauss.
n_gauss = 16

# More rings and longitudes than band-limit 8 needs. MW and MWSS have one n_phi for each
# n_theta. For the other full grids, n_phi is even where the string based API makes it
# odd, and odd where it is even. The reduced Gaussian grids keep every order at
# band-limit 8.
large_samplings = [
    s2fft.MWSampling(n_theta=9, n_phi=17),
    s2fft.MWSSSampling(n_theta=11, n_phi=20),
    s2fft.DriscollHealySampling(n_theta=18, n_phi=18),
    s2fft.GaussLegendreSampling(n_theta=9, n_phi=18),
    s2fft.ClenshawCurtisSampling(n_theta=17, n_phi=17),
    s2fft.Fejer2Sampling(n_theta=17, n_phi=17),
    s2fft.OctahedralGaussianSampling(N=n_gauss),
    s2fft.ReducedGaussianSampling(N=n_gauss),
]


def build_sampling(sampling: str, L: int):
    """
    Sampling object, band-limit and nside (None except for HEALPix). HEALPix needs
    L >= 2 nside (healpix_ifft), so it takes nside 4 and 5 with L = 2 nside, the nside
    values of test_spherical_transform.py. The reduced Gaussian grids take L = 11 and
    12, where the rings near the poles drop orders.
    """
    if sampling == "octahedral":
        return s2fft.OctahedralGaussianSampling(N=n_gauss), L + 5, None
    if sampling == "reduced_gaussian":
        return s2fft.ReducedGaussianSampling(N=n_gauss), L + 5, None
    nside = None
    if sampling == "healpix":
        nside = {6: 4, 7: 5}[L]
        L = 2 * nside
    return s2fft.sampling_scheme_with_default_dimensions(sampling, L, nside), L, nside


@pytest.mark.parametrize("L, L_lower", [(6, 0), (7, 2)])
@pytest.mark.parametrize(
    "spin, reality", [(-2, False), (0, False), (1, False), (0, True)]
)
@pytest.mark.parametrize("sampling", sampling_to_test)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_sht_matches_string_api(flm_generator, L, L_lower, spin, sampling, reality):
    s, L, nside = build_sampling(sampling, L)
    args = (L, spin, nside, sampling, "jax", reality)
    flm = flm_generator(L=L, spin=spin, reality=reality)

    f = sht.inverse(flm, L, s, spin, reality, L_lower)
    f_old = s2fft.inverse(flm, *args, L_lower=L_lower, n_gauss=n_gauss)
    assert f.shape == s.f_shape
    assert jnp.isrealobj(f) == reality
    np.testing.assert_allclose(f, f_old, atol=1e-13)

    flm_new = sht.forward(f, L, s, spin, reality, L_lower)
    flm_old = s2fft.forward(f, *args, L_lower=L_lower, iter=0, n_gauss=n_gauss)
    np.testing.assert_allclose(flm_new, flm_old, atol=1e-13)


@pytest.mark.parametrize("reality", reality_to_test)
@pytest.mark.parametrize("spin", spin_to_test)
@pytest.mark.parametrize("sampling", sampling_to_test)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_forward_noise_matches_string_api(rng, spin, sampling, reality):
    # The signal is not band-limited: the Nyquist modes of the grid are not zero.
    s, L, nside = build_sampling(sampling, 6)
    f = rng.standard_normal(s.f_shape)
    flm_new = sht.forward(f, L, s, spin, reality)
    flm_old = s2fft.forward(
        f, L, spin, nside, sampling, "jax", reality, iter=0, n_gauss=n_gauss
    )
    np.testing.assert_allclose(flm_new, flm_old, atol=1e-13)


@pytest.mark.parametrize("spin", spin_to_test)
@pytest.mark.parametrize("s", large_samplings, ids=lambda s: type(s).__name__)
def test_sht_band_limit_below_the_grid(flm_generator, spin, s):
    L, L_signal = 5, 8
    flm = flm_generator(L=L_signal, spin=spin)
    low = (slice(L), slice(L_signal - L, L_signal + L - 1))
    f = sht.inverse(flm, L_signal, s, spin)
    np.testing.assert_allclose(sht.forward(f, L_signal, s, spin), flm, atol=1e-13)
    np.testing.assert_allclose(sht.forward(f, L, s, spin), flm[low], atol=1e-13)

    flm_padded = np.zeros_like(flm)
    flm_padded[low] = flm[low]
    np.testing.assert_allclose(
        sht.inverse(flm[low], L, s, spin),
        sht.inverse(flm_padded, L_signal, s, spin),
        atol=1e-13,
    )


@pytest.mark.parametrize("sampling", sampling_to_test)
def test_sht_vmap_over_spin(flm_generator, sampling):
    s, L, _ = build_sampling(sampling, 6)
    spins = np.array(spin_to_test)
    flms = np.stack([flm_generator(L=L, spin=spin) for spin in spin_to_test])
    fs = jax.vmap(lambda flm, spin: sht.inverse(flm, L, s, spin))(flms, spins)
    flms_new = jax.vmap(lambda f, spin: sht.forward(f, L, s, spin))(fs, spins)
    for flm, f, flm_new, spin in zip(flms, fs, flms_new, spin_to_test, strict=True):
        np.testing.assert_allclose(f, sht.inverse(flm, L, s, spin), atol=1e-13)
        np.testing.assert_allclose(flm_new, sht.forward(f, L, s, spin), atol=1e-13)


@pytest.mark.parametrize("sampling", sampling_to_test)
@pytest.mark.parametrize("reality", reality_to_test)
def test_sht_gradients(flm_generator, sampling, reality):
    s, L, _ = build_sampling(sampling, 6)
    flm = flm_generator(L=L, reality=reality)
    flm_target = flm_generator(L=L, reality=reality)
    f = sht.inverse(flm, L, s, reality=reality)
    f_target = sht.inverse(flm_target, L, s, reality=reality)

    def inverse_loss(flm):
        f = sht.inverse(flm, L, s, reality=reality)
        return jnp.sum(jnp.abs(f - f_target) ** 2)

    def forward_loss(f):
        flm = sht.forward(f, L, s, reality=reality)
        return jnp.sum(jnp.abs(flm - flm_target) ** 2)

    check_grads(inverse_loss, (flm,), order=1, modes=("rev",))
    check_grads(forward_loss, (f,), order=1, modes=("rev",))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_healpix_iterative_refinement_matches_string_api(flm_generator):
    s, L, nside = build_sampling("healpix", 6)
    f = sht.inverse(flm_generator(L=L), L, s)
    flm = forward_with_iterative_refinement(
        f=f,
        n_iter=2,
        forward_function=partial(sht.forward, L=L, sampling=s),
        backward_function=partial(sht.inverse, L=L, sampling=s),
    )
    flm_old = s2fft.forward(f, L, 0, nside, "healpix", "jax", iter=2)
    np.testing.assert_allclose(flm, flm_old, atol=1e-13)


def test_sht_method(flm_generator):
    # jax_cuda changes only the HEALPix FFT, so on a full grid it runs on any device.
    s, L, _ = build_sampling("gl", 6)
    flm = flm_generator(L=L)
    f = sht.inverse(flm, L, s)
    np.testing.assert_array_equal(sht.inverse(flm, L, s, method="jax_cuda"), f)
    np.testing.assert_array_equal(
        sht.forward(f, L, s, method="jax_cuda"), sht.forward(f, L, s)
    )
    with pytest.raises(ValueError):
        sht.inverse(flm, L, s, method="numpy")
    with pytest.raises(ValueError):
        sht.forward(f, L, s, method="torch")


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="GPU not available")
@pytest.mark.parametrize("L", L_to_test)
@pytest.mark.parametrize(
    "spin, reality", [(-2, False), (0, False), (1, False), (0, True)]
)
def test_healpix_jax_cuda(flm_generator, L, spin, reality):
    s, L, _ = build_sampling("healpix", L)
    flm = flm_generator(L=L, spin=spin, reality=reality)
    f = sht.inverse(flm, L, s, spin, reality)
    f_cuda = sht.inverse(flm, L, s, spin, reality, method="jax_cuda")
    np.testing.assert_allclose(f_cuda, f, atol=1e-13)

    flm_jax = sht.forward(f, L, s, spin, reality)
    flm_cuda = sht.forward(f, L, s, spin, reality, method="jax_cuda")
    np.testing.assert_allclose(flm_cuda, flm_jax, atol=1e-13)

    # Both methods give the same values, so check that the programs call the CUDA FFT.
    inverse = sht.inverse.lower(flm, L, s, spin, reality, method="jax_cuda")
    forward = sht.forward.lower(f, L, s, spin, reality, method="jax_cuda")
    assert "healpix_fft_cuda_c128" in inverse.as_text()
    assert "healpix_fft_cuda_c128" in forward.as_text()


@pytest.mark.parametrize("name", ["forward", "inverse"])
def test_string_api_deprecated(name: str):
    # The old transform warns once and points at its caller, the new one never warns
    s = s2fft.MWSampling(n_theta=6, n_phi=11)
    x = jnp.zeros((6, 11), dtype=jnp.complex128)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        getattr(s2fft, name)(x, 6, method="jax")
        getattr(sht, name)(x, 6, s)
    deprecations = [w for w in record if "s2fft." in str(w.message)]
    assert len(deprecations) == 1
    assert deprecations[0].category is DeprecationWarning
    assert deprecations[0].filename == __file__
    assert f"use s2fft.sht.{name} " in str(deprecations[0].message)


def test_invalid_dimensions():
    with pytest.raises(ValueError):
        s2fft.DriscollHealySampling(n_theta=7, n_phi=13)
    with pytest.raises(ValueError):
        s2fft.ClenshawCurtisSampling(n_theta=8, n_phi=14)
    with pytest.raises(ValueError):
        s2fft.Fejer2Sampling(n_theta=8, n_phi=14)
    with pytest.raises(ValueError):
        s2fft.OctahedralGaussianSampling(N=0)
    with pytest.raises(ValueError):
        s2fft.ReducedGaussianSampling(N=100)
    s = s2fft.GaussLegendreSampling(n_theta=6, n_phi=10)
    with pytest.raises(ValueError):
        sht.inverse(np.zeros((6, 11), dtype=np.complex128), 6, s)
    with pytest.raises(ValueError):
        sht.forward(np.zeros((6, 10)), 6, s)
    with pytest.raises(ValueError):
        sht.forward(np.zeros((6, 11)), 5, s)
    for s in (
        s2fft.MWSampling(n_theta=6, n_phi=12),
        s2fft.MWSSSampling(n_theta=7, n_phi=13),
    ):
        with pytest.raises(ValueError):
            sht.forward(np.zeros(s.f_shape), 6, s)


@pytest.mark.parametrize("L", L_to_test)
@pytest.mark.parametrize("sampling", sampling_to_test)
def test_geometry_matches_string_api(L, sampling):
    s, L, nside = build_sampling(sampling, L)
    assert isinstance(s.thetas, np.ndarray)
    np.testing.assert_array_equal(
        s.thetas, s2_samples.thetas(L, sampling, nside, n_gauss)
    )
    np.testing.assert_allclose(
        s.quadrature_weights(L),
        quadrature_jax.quad_weights(L, sampling, nside, n_gauss),
        rtol=1e-15,
    )
    assert s.f_shape == s2_samples.f_shape(L, sampling, nside, n_gauss)
    if s2_samples.is_reduced_gaussian(sampling):
        # s2_samples.ftm_shape does not support these grids
        assert s.ftm_shape(L) == (2 * n_gauss, 2 * L - 1)
    else:
        assert s.ftm_shape(L) == s2_samples.ftm_shape(L, sampling, nside)
    assert s.includes_north_pole == s2_samples.includes_north_pole(sampling)
    assert s.includes_south_pole == s2_samples.includes_south_pole(sampling)
    assert s.is_equiangular == s2_samples.is_equiangular_in_theta(sampling)
    if sampling in ("healpix", "octahedral", "reduced_gaussian"):
        assert all(isinstance(phi, np.ndarray) for phi in s.phis)
        assert tuple(phi.size for phi in s.phis) == tuple(s.n_phi)
        assert sum(s.n_phi) == s.f_shape[0]
    else:
        assert isinstance(s.phis, np.ndarray)
        np.testing.assert_array_equal(s.phis, s2_samples.phis_equiang(L, sampling))


@pytest.mark.parametrize("sampling", sampling_to_test)
def test_sampling_pytree(sampling):
    s, _, _ = build_sampling(sampling, 6)
    leaves, treedef = jax.tree.flatten(s)
    assert leaves == []
    rebuilt = jax.tree.unflatten(treedef, leaves)
    assert rebuilt == s
    assert hash(rebuilt) == hash(s)


@pytest.mark.parametrize("L", L_to_test)
def test_alm_layouts(flm_generator, L):
    flm = flm_generator(L=L)
    alm = s2fft.Alm(array=flm, L=L)
    alm_1d = alm.to_1d()
    assert alm_1d.layout == "1d"
    np.testing.assert_array_equal(alm_1d.array, reindex.flm_2d_to_1d_fast(flm, L))
    np.testing.assert_array_equal(alm_1d.to_2d().array, flm)

    flm_real = flm_generator(L=L, reality=True)
    alm_real = s2fft.Alm(array=flm_real, L=L, reality=True)
    alm_hp = alm_real.to_hp()
    assert alm_hp.layout == "hp"
    np.testing.assert_allclose(alm_hp.to_2d().array, flm_real, atol=1e-14)

    # A conversion to the layout already held returns the same Alm.
    assert alm.to_2d() is alm
    assert alm_1d.to_1d() is alm_1d
    assert alm_hp.to_hp() is alm_hp


@pytest.mark.parametrize("L", L_to_test)
def test_alm_layout_from_shape(flm_generator, L):
    flm = flm_generator(L=L, reality=True)
    flm_1d = reindex.flm_2d_to_1d_fast(flm, L)
    flm_hp = reindex.flm_2d_to_hp_fast(flm, L)
    assert s2fft.Alm(array=flm, L=L).layout == "2d"
    assert s2fft.Alm(array=flm_1d, L=L).layout == "1d"
    assert s2fft.Alm(array=flm_hp, L=L).layout == "hp"
    assert s2fft.Alm(array=np.stack([flm_1d, flm_1d]), L=L).layout == "1d"
    with pytest.raises(ValueError):
        s2fft.Alm(array=flm[:, :-1], L=L)


@pytest.mark.parametrize("L", L_to_test)
def test_alm_layouts_batch(flm_generator, L):
    flms = np.stack([flm_generator(L=L, reality=True) for _ in range(3)])
    alm = s2fft.Alm(array=flms, L=L, reality=True)
    assert alm.layout == "2d"

    alm_1d = alm.to_1d()
    assert alm_1d.array.shape == (3, L**2)
    for i in range(3):
        np.testing.assert_array_equal(
            alm_1d.array[i], reindex.flm_2d_to_1d_fast(flms[i], L)
        )
    np.testing.assert_array_equal(alm_1d.to_2d().array, flms)

    alm_hp = alm.to_hp()
    assert alm_hp.array.shape == (3, L * (L + 1) // 2)
    for i in range(3):
        np.testing.assert_array_equal(
            alm_hp.array[i], reindex.flm_2d_to_hp_fast(flms[i], L)
        )
    np.testing.assert_allclose(alm_hp.to_2d().array, flms, atol=1e-14)


@pytest.mark.healpy
@pytest.mark.parametrize("L", L_to_test)
def test_alm_cl_matches_healpy(flm_generator, L):
    import healpy

    a = s2fft.Alm(array=flm_generator(L=L, reality=True), L=L, reality=True)
    b = s2fft.Alm(array=flm_generator(L=L, reality=True), L=L, reality=True)
    a_hp = np.asarray(a.to_hp().array)
    b_hp = np.asarray(b.to_hp().array)
    np.testing.assert_allclose(a.cl(), healpy.alm2cl(a_hp, lmax=L - 1), rtol=1e-12)
    np.testing.assert_allclose(
        a.cl(b), healpy.alm2cl(a_hp, b_hp, lmax=L - 1), rtol=1e-12
    )


@pytest.mark.parametrize("L", L_to_test)
def test_alm_arithmetic(flm_generator, L):
    flm_a = flm_generator(L=L)
    flm_b = flm_generator(L=L)
    a = s2fft.Alm(array=flm_a, L=L)
    b = s2fft.Alm(array=flm_b, L=L)
    np.testing.assert_array_equal((a + b).array, flm_a + flm_b)
    with pytest.raises(ValueError):
        a + s2fft.Alm(array=flm_b, L=L, spin=1)

    np.testing.assert_array_equal((a * 2.5).array, flm_a * 2.5)
    b_ell = np.arange(1, L + 1, dtype=np.float64)
    np.testing.assert_array_equal((a * b_ell[:, None]).array, flm_a * b_ell[:, None])


@pytest.mark.parametrize("L", L_to_test)
def test_alm_rotate(flm_generator, L):
    flm = flm_generator(L=L)
    rotated = s2fft.Alm(array=flm, L=L).rotate(0.1, 0.2, 0.3)
    np.testing.assert_array_equal(
        rotated.array, rotation.rotate_flms(flm, L, (0.1, 0.2, 0.3))
    )

    flms = np.stack([flm_generator(L=L) for _ in range(3)])
    rotated_batch = s2fft.Alm(array=flms, L=L).rotate(0.1, 0.2, 0.3)
    assert rotated_batch.array.shape == flms.shape
    for i in range(3):
        np.testing.assert_allclose(
            rotated_batch.array[i],
            rotation.rotate_flms(flms[i], L, (0.1, 0.2, 0.3)),
            atol=1e-14,
        )
