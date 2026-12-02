import jax
import numpy as np
import pytest

import s2fft
from s2fft.precompute_transforms import spherical as precompute_spherical
from s2fft.sampling import reindex, s2_samples
from s2fft.transforms import wigner
from s2fft.utils import quadrature_jax, rotation

jax.config.update("jax_enable_x64", True)

L_to_test = [6, 7]
spin_to_test = [-2, 0, 1]
reality_to_test = [False, True]
sampling_to_test = ["mw", "mwss", "dh", "gl", "cc", "f2", "healpix"]
wigner_sampling_to_test = ["mw", "mwss", "dh", "gl", "healpix"]

equiangular_classes = {
    "mw": s2fft.MWSampling,
    "mwss": s2fft.MWSSSampling,
    "dh": s2fft.DriscollHealySampling,
    "gl": s2fft.GaussLegendreSampling,
    "cc": s2fft.ClenshawCurtisSampling,
    "f2": s2fft.Fejer2Sampling,
}


def build_sampling(sampling: str, L: int, spin: int, reality: bool):
    """
    Sampling object and its nside (None for equiangular schemes). HEALPix needs
    L >= 2 nside (healpix_ifft), so it takes nside 4 and 5 with L = 2 nside, the nside
    values of test_spherical_transform.py.
    """
    if sampling == "healpix":
        nside = {6: 4, 7: 5}[L]
        return s2fft.HealpixSampling(
            L=2 * nside, nside=nside, spin=spin, reality=reality
        ), nside
    return equiangular_classes[sampling](L=L, spin=spin, reality=reality), None


@pytest.mark.parametrize("L", L_to_test)
@pytest.mark.parametrize("spin", spin_to_test)
@pytest.mark.parametrize("sampling", sampling_to_test)
@pytest.mark.parametrize("reality", reality_to_test)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_sht_matches_old_api(flm_generator, L, spin, sampling, reality):
    if reality and spin != 0:
        pytest.skip("generate_flm does not give a real signal at spin != 0.")
    s, nside = build_sampling(sampling, L, spin, reality)
    flm = flm_generator(L=s.L, spin=spin, reality=reality)

    f_old = s2fft.inverse(
        flm, s.L, spin, nside, sampling, method="jax", reality=reality
    )
    f_new = s.inverse_sht(s2fft.Alm(array=flm, L=s.L, spin=spin, reality=reality))
    np.testing.assert_array_equal(f_new, f_old)

    flm_old = s2fft.forward(
        f_old, s.L, spin, nside, sampling, method="jax", reality=reality
    )
    alm = s.forward_sht(f_old)
    assert (alm.L, alm.spin, alm.reality, alm.layout) == (s.L, spin, reality, "2d")
    np.testing.assert_array_equal(alm.array, flm_old)

    if sampling == "healpix":
        flm_old_iter = s2fft.forward(
            f_old, s.L, spin, nside, sampling, method="jax", reality=reality, iter=2
        )
        np.testing.assert_array_equal(s.forward_sht(f_old, iter=2).array, flm_old_iter)


@pytest.mark.parametrize("L", L_to_test)
@pytest.mark.parametrize("sampling", wigner_sampling_to_test)
@pytest.mark.parametrize("reality", reality_to_test)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_wigner_matches_old_api(flmn_generator, L, sampling, reality):
    N = 2
    s, nside = build_sampling(sampling, L, 0, reality)
    flmn = flmn_generator(L=s.L, N=N, reality=reality)

    f_old = wigner.inverse(flmn, s.L, N, nside, sampling, method="jax", reality=reality)
    np.testing.assert_array_equal(s.inverse_wigner(flmn, N), f_old)

    flmn_old = wigner.forward(
        f_old, s.L, N, nside, sampling, method="jax", reality=reality
    )
    np.testing.assert_array_equal(s.forward_wigner(f_old, N), flmn_old)


@pytest.mark.parametrize("L", L_to_test)
@pytest.mark.parametrize("spin", spin_to_test)
@pytest.mark.parametrize("sampling", sampling_to_test)
@pytest.mark.parametrize("reality", reality_to_test)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_precompute_matches_old_api(flm_generator, L, spin, sampling, reality):
    if reality and spin != 0:
        pytest.skip("generate_flm does not give a real signal at spin != 0.")
    s, nside = build_sampling(sampling, L, spin, reality)
    flm = flm_generator(L=s.L, spin=spin, reality=reality)

    f_old = precompute_spherical.inverse(
        flm, s.L, spin, None, sampling, reality, "jax", nside
    )
    f_new = s.inverse_precompute(
        s2fft.Alm(array=flm, L=s.L, spin=spin, reality=reality)
    )
    np.testing.assert_array_equal(f_new, f_old)

    flm_old = precompute_spherical.forward(
        f_old, s.L, spin, None, sampling, reality, "jax", nside
    )
    np.testing.assert_array_equal(s.forward_precompute(f_old).array, flm_old)


@pytest.mark.parametrize("L", L_to_test)
@pytest.mark.parametrize("sampling", sampling_to_test)
def test_fields(L, sampling):
    s, nside = build_sampling(sampling, L, 0, False)
    np.testing.assert_array_equal(s.thetas, s2_samples.thetas(s.L, sampling, nside))
    np.testing.assert_array_equal(
        s.weights, quadrature_jax.quad_weights(s.L, sampling, nside)
    )
    assert s.shape == s2_samples.f_shape(s.L, sampling, nside)


@pytest.mark.parametrize("sampling", sampling_to_test)
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_pytree(flm_generator, sampling):
    s, nside = build_sampling(sampling, 6, 0, False)

    leaves, treedef = jax.tree.flatten(s)
    assert len(leaves) == 2
    assert leaves[0] is s.thetas
    assert leaves[1] is s.weights

    # Unflatten passes the leaves as they are: __post_init__ does not recompute them.
    rebuilt = jax.tree.unflatten(treedef, leaves)
    assert type(rebuilt) is type(s)
    assert rebuilt.thetas is s.thetas
    assert rebuilt.weights is s.weights
    assert (rebuilt.L, rebuilt.spin, rebuilt.reality, rebuilt.L_lower) == (
        s.L,
        s.spin,
        s.reality,
        s.L_lower,
    )

    # Stand-in leaves such as None stay as they are.
    stand_in = jax.tree.map(lambda x: None, s)
    assert stand_in.thetas is None
    assert stand_in.weights is None

    flm = flm_generator(L=s.L)
    f = s2fft.inverse(flm, s.L, 0, nside, sampling, method="jax")
    flm_jit = jax.jit(lambda s, f: s.forward_sht(f).array)(s, f)
    np.testing.assert_allclose(flm_jit, s.forward_sht(f).array, atol=1e-14)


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
    np.testing.assert_array_equal((a * b_ell).array, flm_a * b_ell[:, None])


@pytest.mark.parametrize("L", L_to_test)
def test_alm_rotate(flm_generator, L):
    flm = flm_generator(L=L)
    rotated = s2fft.Alm(array=flm, L=L).rotate(0.1, 0.2, 0.3)
    np.testing.assert_array_equal(
        rotated.array, rotation.rotate_flms(flm, L, (0.1, 0.2, 0.3))
    )


@pytest.mark.parametrize(
    "cls", [s2fft.OctahedralGaussianSampling, s2fft.ReducedGaussianSampling]
)
def test_reduced_grids_not_implemented(cls):
    with pytest.raises(NotImplementedError):
        cls(L=8, N=4)
