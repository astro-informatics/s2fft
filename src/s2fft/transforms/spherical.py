from functools import partial

import jax.numpy as jnp
import numpy as np
from jax import jit

from s2fft.sampling import s2_samples as samples
from s2fft.transforms import _ftm_flm_primitive as ftm_flm_prim
from s2fft.transforms import c_backend_spherical as c_sph
from s2fft.transforms import otf_recursions as otf
from s2fft.utils import healpix_ffts as hp
from s2fft.utils import (
    iterative_refinement,
    quadrature,
    quadrature_jax,
    resampling,
    resampling_jax,
    torch_wrapper,
)
from s2fft.utils import reduced_gaussian_ffts as rg
from s2fft.utils.deprecation import (
    warn_precomps_deprecated,
    warn_spmd_deprecated,
    warn_string_api_deprecated,
)


def inverse(
    flm: np.ndarray,
    L: int,
    spin: int = 0,
    nside: int = None,
    sampling: str = "mw",
    method: str = "numpy",
    reality: bool = False,
    precomps: list = None,
    spmd: bool = False,
    L_lower: int = 0,
    _ssht_backend: int = 1,
    n_gauss: int = None,
) -> np.ndarray:
    r"""
    Wrapper for the inverse spin-spherical harmonic transform.

    This function is deprecated, and calling it warns: it will be removed in version
    2.2. Use :func:`s2fft.transforms.sht.inverse`, which takes a sampling object.

    Args:
        flm (np.ndarray): Spherical harmonic coefficients.

        L (int): Harmonic band-limit.

        spin (int, optional): Harmonic spin. Defaults to 0.

        nside (int, optional): HEALPix Nside resolution parameter.  Only required
            if sampling="healpix".  Defaults to None.

        sampling (str, optional): Sampling scheme.  Supported sampling schemes include
            {"mw", "mwss", "dh", "gl", "healpix", "cc", "f2", "octahedral",
            "reduced_gaussian"}.  The last two are not supported by the "numpy" method,
            and their CUDA implementation ("jax_cuda") is coming soon.  Defaults to
            "mw".

        method (str, optional): Execution mode in {"numpy", "jax", "jax_cuda",
            "jax_ssht", "jax_healpy"}. Defaults to "numpy".

        reality (bool, optional): Whether the signal on the sphere is real.  If so,
            conjugate symmetry is exploited to reduce computational costs.  Defaults to
            False.

        precomps (List[np.ndarray]): Deprecated and ignored, and passing it warns: the
            recursions evaluate their starting values and coefficients on the fly, so
            arrays passed here have no effect, and gradients with respect to them are
            zero. It will be removed in a future release.

        spmd (bool, optional): Deprecated and ignored, and passing True warns: the
            transform runs on one device. It will be removed in a future release.
            Defaults to False.

        L_lower (int, optional): Harmonic lower-bound. Transform will only be computed
            for :math:`\texttt{L_lower} \leq \ell < \texttt{L}`. Defaults to 0.

        _ssht_backend (int, optional, experimental): Whether to default to SSHT core
            (set to 0) recursions or pick up ducc0 (set to 1) accelerated experimental
            backend. Use with caution.

        n_gauss (int, optional): Gaussian grid number :math:`N`, the number of
            :math:`\theta` rings between a pole and the equator.  Only required if
            sampling="octahedral" or "reduced_gaussian".  Defaults to None.

    Raises:
        ValueError: Transform method not recognised.

        ValueError: Sampling "octahedral" or "reduced_gaussian" with method "numpy" or
            "jax_ssht".

    Returns:
        np.ndarray: Signal on the sphere.

    """
    warn_string_api_deprecated("inverse")
    if spmd:
        warn_spmd_deprecated()
    if precomps is not None:
        warn_precomps_deprecated()
    if method not in _inverse_functions:
        raise ValueError(f"Method {method} not recognised.")
    if samples.is_reduced_gaussian(sampling) and method in ("numpy", "jax_ssht"):
        raise ValueError(
            f"Method {method} does not support sampling={sampling}, "
            'use method "jax" or "torch".'
        )

    inverse_kwargs = {"flm": flm, "L": L}
    if method in ("numpy", "jax", "jax_cuda", "torch"):
        inverse_kwargs.update(sampling=sampling, L_lower=L_lower)
    if method in ("jax", "jax_cuda", "torch"):
        inverse_kwargs["n_gauss"] = n_gauss
    if method == "jax_healpy":
        if sampling.lower() != "healpix":
            raise ValueError("Healpy only supports healpix sampling.")
    else:
        inverse_kwargs.update(spin=spin, reality=reality)
    if method == "jax_ssht":
        if sampling.lower() == "healpix":
            raise ValueError("SSHT does not support healpix sampling.")
        ssht_sampling = ["mw", "mwss", "dh", "gl"].index(sampling.lower())
        inverse_kwargs.update(ssht_sampling=ssht_sampling, _ssht_backend=_ssht_backend)
    else:
        inverse_kwargs["nside"] = nside

    return _inverse_functions[method](**inverse_kwargs)


def inverse_numpy(
    flm: np.ndarray,
    L: int,
    spin: int = 0,
    nside: int = None,
    sampling: str = "mw",
    reality: bool = False,
    precomps: list = None,
    L_lower: int = 0,
) -> np.ndarray:
    r"""
    Compute the inverse spin-spherical harmonic transform (numpy).

    Uses separation of variables and exploits the Price & McEwen recursion for accelerated
    and numerically stable Wiger-d on-the-fly recursions. The memory overhead for this
    function is theoretically :math:`\mathcal{O}(L^2)`.

    Args:
        flm (np.ndarray): Spherical harmonic coefficients.

        L (int): Harmonic band-limit.

        spin (int, optional): Harmonic spin. Defaults to 0.

        nside (int, optional): HEALPix Nside resolution parameter.  Only required
            if sampling="healpix".  Defaults to None.

        sampling (str, optional): Sampling scheme.  Supported sampling schemes include
            {"mw", "mwss", "dh", "gl", "healpix", "cc", "f2"}.  Defaults to "mw".

        reality (bool, optional): Whether the signal on the sphere is real.  If so,
            conjugate symmetry is exploited to reduce computational costs.  Defaults to
            False.

        precomps (List[np.ndarray]): Deprecated and ignored, and passing it warns: the
            recursions evaluate their starting values and coefficients on the fly, so
            arrays passed here have no effect, and gradients with respect to them are
            zero. It will be removed in a future release.

        L_lower (int, optional): Harmonic lower-bound. Transform will only be computed
            for :math:`\texttt{L_lower} \leq \ell < \texttt{L}`. Defaults to 0.

    Returns:
        np.ndarray: Signal on the sphere.

    """
    if precomps is not None:
        warn_precomps_deprecated()
    # Define latitudinal sample positions and Fourier offsets
    thetas = samples.thetas(L, sampling, nside)
    m_offset = samples.m_offset(L, sampling)
    m_start_ind = L - 1 if reality else 0
    L0 = L_lower

    # Copy flm argument to avoid in-place updates being propagated back to caller
    flm = flm.copy()

    # Apply harmonic normalisation
    flm[L0:] = np.einsum(
        "lm,l->lm", flm[L0:], np.sqrt((2 * np.arange(L0, L) + 1) / (4 * np.pi))
    )

    # Perform latitudinal wigner-d recursions
    ftm = otf.inverse_latitudinal_step(
        flm, thetas, L, spin, nside, sampling, reality, None, L0
    )

    # Remove south pole singularity
    if samples.includes_south_pole(sampling):
        ftm[-1] = 0
        ftm[-1, L - 1 + spin + m_offset] = np.sum(
            (-1) ** abs(np.arange(L0, L) - spin) * flm[L0:, L - 1 + spin]
        )
    # Remove north pole singularity
    if samples.includes_north_pole(sampling):
        ftm[0] = 0
        ftm[0, L - 1 - spin + m_offset] = np.sum(flm[L0:, L - 1 - spin])

    # Correct healpix theta row offsets
    if sampling.lower() == "healpix":
        phase_shifts = hp.ring_phase_shifts_hp(L, nside, False, reality)
        ftm[:, m_start_ind + m_offset :] *= phase_shifts

    # Perform longitundal Fast Fourier Transforms
    ftm *= (-1) ** spin
    if sampling.lower() == "healpix":
        if reality:
            ftm[:, m_offset : L - 1 + m_offset] = np.flip(
                np.conj(ftm[:, L - 1 + m_offset + 1 :]), axis=-1
            )
        return hp.healpix_ifft(ftm, L, nside, "numpy", reality)
    else:
        if reality:
            return np.fft.irfft(
                ftm[:, L - 1 + m_offset :],
                samples.nphi_equiang(L, sampling),
                axis=1,
                norm="forward",
            )
        else:
            return np.fft.ifft(np.fft.ifftshift(ftm, axes=1), axis=1, norm="forward")


def inverse_jax(
    flm: jnp.ndarray,
    L: int,
    spin: int = 0,
    nside: int = None,
    sampling: str = "mw",
    reality: bool = False,
    precomps: list = None,
    spmd: bool = False,
    L_lower: int = 0,
    use_cuda_custom_primitive: bool = False,
    n_gauss: int = None,
) -> jnp.ndarray:
    r"""
    Compute the inverse spin-spherical harmonic transform (JAX).

    Uses separation of variables and exploits the Price & McEwen recursion for accelerated
    and numerically stable Wiger-d on-the-fly recursions. The memory overhead for this
    function is theoretically :math:`\mathcal{O}(L^2)`. This is a JAX implementation of
    :func:`~inverse_numpy`.

    Warning:
        On the reduced Gaussian grids ("octahedral", "reduced_gaussian") ring :math:`t`
        takes only the orders :math:`|m| \leq` `m_max[t]` of
        :func:`~s2fft.sampling.s2_samples.m_max_reduced_gaussian`, as ECMWF's ectrans
        does, so the transform is exact only where `m_max[t]` = L - 1 on every ring.

    Note:
        On the two-core CPUs of the GitHub workflow runners, the concurrent ring FFTs
        of the reduced Gaussian grids can occupy every thread of XLA's CPU thread pool
        and deadlock, as in the Wigner transform on N320. Setting the environment
        variable ``XLA_FLAGS=--xla_cpu_multi_thread_eigen=false`` before starting Python
        avoids the deadlock.

    Args:
        flm (jnp.ndarray): Spherical harmonic coefficients.

        L (int): Harmonic band-limit.

        spin (int, optional): Harmonic spin. Defaults to 0.

        nside (int, optional): HEALPix Nside resolution parameter.  Only required
            if sampling="healpix".  Defaults to None.

        sampling (str, optional): Sampling scheme.  Supported sampling schemes include
            {"mw", "mwss", "dh", "gl", "healpix", "cc", "f2", "octahedral",
            "reduced_gaussian"}.  Defaults to "mw".

        reality (bool, optional): Whether the signal on the sphere is real.  If so,
            conjugate symmetry is exploited to reduce computational costs.  Defaults to
            False.

        precomps (List[jnp.ndarray]): Deprecated and ignored, and passing it warns: the
            recursions evaluate their starting values and coefficients on the fly, so
            arrays passed here have no effect, and gradients with respect to them are
            zero. It will be removed in a future release.

        spmd (bool, optional): Deprecated and ignored, and passing True warns: the
            transform runs on one device. It will be removed in a future release.
            Defaults to False.

        L_lower (int, optional): Harmonic lower-bound. Transform will only be computed
            for :math:`\texttt{L_lower} \leq \ell < \texttt{L}`. Defaults to 0.

        use_cuda_custom_primitive (bool, optional): Whether to use a custom CUDA
            primitive for computing the fast Fourier transforms of the rings when
            running on a CUDA compatible GPU device. Using a custom primitive reduces
            long compilation times when just-in-time compiling. Implemented for
            `sampling = "healpix"`, and coming soon for "octahedral" and
            "reduced_gaussian". Defaults to `False`.

        n_gauss (int, optional): Gaussian grid number :math:`N`, the number of
            :math:`\theta` rings between a pole and the equator.  Only required if
            sampling="octahedral" or "reduced_gaussian".  Defaults to None.

    Returns:
        jnp.ndarray: Signal on the sphere.

    Raises:
        RuntimeError: If JAX's 64-bit floats are disabled (``jax_enable_x64``), which
            the Wigner-d recursion needs.

        NotImplementedError: If `use_cuda_custom_primitive` is set with sampling
            "octahedral" or "reduced_gaussian".

    """
    if spmd:
        warn_spmd_deprecated()
    if precomps is not None:
        warn_precomps_deprecated()
    return _inverse_jax(
        flm,
        L,
        spin,
        nside,
        sampling,
        reality,
        L_lower,
        use_cuda_custom_primitive,
        n_gauss,
    )


@partial(jit, static_argnums=(1, 3, 4, 5, 6, 7, 8))
def _inverse_jax(
    flm,
    L,
    spin,
    nside,
    sampling,
    reality,
    L_lower,
    use_cuda_custom_primitive,
    n_gauss,
):
    """Implementation of :func:`inverse_jax`, jitted, without its deprecated arguments."""
    # Define latitudinal sample positions and Fourier offsets
    thetas = samples.thetas(L, sampling, nside, n_gauss)
    m_offset = samples.m_offset(L, sampling)
    m_start_ind = L - 1 if reality else 0

    # Apply harmonic normalisation
    flm = flm.at[L_lower:].set(
        jnp.einsum(
            "lm,l->lm",
            flm[L_lower:],
            jnp.sqrt((2 * jnp.arange(L_lower, L) + 1) / (4 * jnp.pi)),
            optimize=True,
        )
    )

    # Perform latitudinal wigner-d recursions via custom JAX primitive.
    # The primitive registers transpose, JVP and vmap rules so that grad,
    # vmap, and their compositions all work without falling back to the
    # generic ``custom_vjp`` machinery.
    ftm = ftm_flm_prim.flm_to_ftm(
        flm,
        thetas,
        L=L,
        spin=spin,
        nside=nside,
        sampling=sampling,
        reality=reality,
        spmd=False,
        L_lower=L_lower,
    )

    # Correct healpix theta row offsets
    if sampling.lower() == "healpix":
        phase_shifts = hp.ring_phase_shifts_hp_jax(L, nside, False, reality)
        ftm = ftm.at[:, m_start_ind + m_offset :].multiply(phase_shifts)

    # Perform longitundal Fast Fourier Transforms
    ftm *= (-1) ** jnp.abs(spin)
    if reality:
        ftm = ftm.at[:, m_offset : L - 1 + m_offset].set(
            jnp.flip(jnp.conj(ftm[:, L - 1 + m_offset + 1 :]), axis=-1)
        )
    if sampling.lower() == "healpix":
        if use_cuda_custom_primitive:
            return hp.healpix_ifft(ftm, L, nside, "cuda", reality)
        else:
            return hp.healpix_ifft(ftm, L, nside, "jax")
    elif samples.is_reduced_gaussian(sampling):
        if use_cuda_custom_primitive:
            raise NotImplementedError(
                f"The custom CUDA primitive for sampling={sampling} is coming soon."
            )
        f = rg.reduced_gaussian_ifft_jax(ftm, L, sampling, n_gauss)
        return jnp.real(f) if reality else f
    else:
        ftm = jnp.conj(jnp.fft.ifftshift(ftm, axes=1))
        f = jnp.conj(jnp.fft.fft(ftm, axis=1, norm="backward"))
        return jnp.real(f) if reality else f


inverse_torch = torch_wrapper.wrap_as_torch_function(inverse_jax)


def forward(
    f: np.ndarray,
    L: int,
    spin: int = 0,
    nside: int | None = None,
    sampling: str = "mw",
    method: str = "numpy",
    reality: bool = False,
    precomps: list | None = None,
    spmd: bool = False,
    L_lower: int = 0,
    iter: int | None = None,
    _ssht_backend: int = 1,
    n_gauss: int | None = None,
) -> np.ndarray:
    r"""
    Wrapper for the forward spin-spherical harmonic transform.

    This function is deprecated, and calling it warns: it will be removed in version
    2.2. Use :func:`s2fft.transforms.sht.forward`, which takes a sampling object.

    Args:
        f (np.ndarray): Signal on the sphere.

        L (int): Harmonic band-limit.

        spin (int, optional): Harmonic spin. Defaults to 0.

        nside (int, optional): HEALPix Nside resolution parameter.  Only required
            if sampling="healpix".  Defaults to None.

        sampling (str, optional): Sampling scheme.  Supported sampling schemes include
            {"mw", "mwss", "dh", "gl", "healpix", "cc", "f2", "octahedral",
            "reduced_gaussian"}.  The last two are not supported by the "numpy" method,
            and their CUDA implementation ("jax_cuda") is coming soon.  Defaults to
            "mw".

        method (str, optional): Execution mode in {"numpy", "jax", "jax_cuda",
            jax_ssht", "jax_healpy"}. Defaults to "numpy".

        reality (bool, optional): Whether the signal on the sphere is real.  If so,
            conjugate symmetry is exploited to reduce computational costs.  Defaults to
            False.

        precomps (List[np.ndarray]): Deprecated and ignored, and passing it warns: the
            recursions evaluate their starting values and coefficients on the fly, so
            arrays passed here have no effect, and gradients with respect to them are
            zero. It will be removed in a future release.

        spmd (bool, optional): Deprecated and ignored, and passing True warns: the
            transform runs on one device. It will be removed in a future release.
            Defaults to False.

        L_lower (int, optional): Harmonic lower-bound. Transform will only be computed
            for :math:`\texttt{L_lower} \leq \ell < \texttt{L}`. Defaults to 0.

        iter (int, optional): Number of iterative refinement iterations to use to
            improve accuracy of forward transform (as an inverse of inverse transform).
            Primarily of use with HEALPix sampling for which there is not a sampling
            theorem, and round-tripping through the forward and inverse transforms will
            introduce an error. If set to `None`, the default, 3 iterations will be used
            if :code:`sampling == "healpix"` and :code:`method == "jax_healpy"` and zero
            otherwise. Not used for `jax_ssht` method.

        _ssht_backend (int, optional, experimental): Whether to default to SSHT core
            (set to 0) recursions or pick up ducc0 (set to 1) accelerated experimental
            backend. Use with caution.

        n_gauss (int, optional): Gaussian grid number :math:`N`, the number of
            :math:`\theta` rings between a pole and the equator.  Only required if
            sampling="octahedral" or "reduced_gaussian".  Defaults to None.

    Raises:
        ValueError: Transform method not recognised.

        ValueError: Sampling "octahedral" or "reduced_gaussian" with method "numpy" or
            "jax_ssht".

    Returns:
        np.ndarray: Spherical harmonic coefficients.

    """
    warn_string_api_deprecated("forward")
    if spmd:
        warn_spmd_deprecated()
    if precomps is not None:
        warn_precomps_deprecated()
    if method not in _forward_functions:
        raise ValueError(f"Method {method} not recognised.")
    if samples.is_reduced_gaussian(sampling) and method in ("numpy", "jax_ssht"):
        raise ValueError(
            f"Method {method} does not support sampling={sampling}, "
            'use method "jax" or "torch".'
        )

    if iter is None:
        iter = 3 if sampling.lower() == "healpix" and method == "jax_healpy" else 0

    forward_kwargs = {"f": f, "L": L}
    if method in ("numpy", "jax", "jax_cuda", "torch"):
        forward_kwargs.update(sampling=sampling, L_lower=L_lower)
    if method in ("jax", "jax_cuda", "torch"):
        forward_kwargs["n_gauss"] = n_gauss
    if method == "jax_healpy":
        if sampling.lower() != "healpix":
            raise ValueError("Healpy only supports healpix sampling.")
        forward_kwargs["iter"] = iter
    else:
        forward_kwargs.update(spin=spin, reality=reality)
    if method == "jax_ssht":
        if sampling.lower() == "healpix":
            raise ValueError("SSHT does not support healpix sampling.")
        ssht_sampling = ["mw", "mwss", "dh", "gl"].index(sampling.lower())
        forward_kwargs.update(ssht_sampling=ssht_sampling, _ssht_backend=_ssht_backend)
    else:
        forward_kwargs["nside"] = nside

    if iter > 0 and method != "jax_healpy":
        f = forward_kwargs.pop("f")
        inverse_kwargs = forward_kwargs.copy()
        return iterative_refinement.forward_with_iterative_refinement(
            f=f,
            n_iter=iter,
            forward_function=partial(_forward_functions[method], **forward_kwargs),
            backward_function=partial(_inverse_functions[method], **inverse_kwargs),
        )
    else:
        return _forward_functions[method](**forward_kwargs)


def forward_numpy(
    f: np.ndarray,
    L: int,
    spin: int = 0,
    nside: int = None,
    sampling: str = "mw",
    reality: bool = False,
    precomps: list = None,
    L_lower: int = 0,
) -> np.ndarray:
    r"""
    Compute the forward spin-spherical harmonic transform (JAX).

    Uses separation of variables and exploits the Price & McEwen recursion for accelerated
    and numerically stable Wiger-d on-the-fly recursions. The memory overhead for this
    function is theoretically :math:`\mathcal{O}(L^2)`.

    Args:
        f (np.ndarray): Signal on the sphere

        L (int): Harmonic band-limit.

        spin (int, optional): Harmonic spin. Defaults to 0.

        nside (int, optional): HEALPix Nside resolution parameter.  Only required
            if sampling="healpix".  Defaults to None.

        sampling (str, optional): Sampling scheme.  Supported sampling schemes include
            {"mw", "mwss", "dh", "gl", "healpix", "cc", "f2"}.  Defaults to "mw".

        reality (bool, optional): Whether the signal on the sphere is real.  If so,
            conjugate symmetry is exploited to reduce computational costs.  Defaults to
            False.

        precomps (List[np.ndarray]): Deprecated and ignored, and passing it warns: the
            recursions evaluate their starting values and coefficients on the fly, so
            arrays passed here have no effect, and gradients with respect to them are
            zero. It will be removed in a future release.

        L_lower (int, optional): Harmonic lower-bound. Transform will only be computed
            for :math:`\texttt{L_lower} \leq \ell < \texttt{L}`. Defaults to 0.

    Returns:
        np.ndarray: Spherical harmonic coefficients

    """
    if precomps is not None:
        warn_precomps_deprecated()
    # Resample mw onto mwss and double resolution of both
    if sampling.lower() == "mw":
        f = resampling.mw_to_mwss(f, L, spin)
    if sampling.lower() in ["mw", "mwss"]:
        sampling = "mwss"
        f = resampling.upsample_by_two_mwss(f, L, spin)
        thetas = samples.thetas(2 * L, sampling)
    else:
        thetas = samples.thetas(L, sampling, nside)

    # Define latitudinal sample positions and Fourier offsets
    weights = quadrature.quad_weights_transform(L, sampling, 0, nside)
    m_offset = samples.m_offset(L, sampling)
    m_start_ind = L - 1 if reality else 0
    L0 = L_lower

    # Perform longitundal Fast Fourier Transforms
    if sampling.lower() == "healpix":
        ftm = hp.healpix_fft(f, L, nside, "numpy", reality)
    else:
        if reality:
            t = np.fft.rfft(np.real(f), axis=1, norm="backward")
            if m_offset != 0:
                t = t[:, :-1]
            ftm = np.zeros_like(f).astype(np.complex128)
            ftm[:, L - 1 + m_offset :] = t
        else:
            ftm = np.fft.fftshift(np.fft.fft(f, axis=1, norm="backward"), axes=1)

    # Apply quadrature weights
    ftm = np.einsum("tm,t->tm", ftm, weights)

    # Correct healpix theta row offsets
    if sampling.lower() == "healpix":
        phase_shifts = hp.ring_phase_shifts_hp(L, nside, True, reality)
        ftm[:, m_start_ind + m_offset :] *= phase_shifts

    # For a real signal the columns m < 0 of ftm are the conjugates of those m > 0.
    # They are not used at spin 0, but are at other spins.
    if reality:
        ftm[:, m_offset : L - 1 + m_offset] = np.flip(
            np.conj(ftm[:, L + m_offset :]), axis=-1
        )

    # Perform latitudinal wigner-d recursions
    if samples.includes_both_poles(sampling):
        flm = otf.forward_latitudinal_step(
            ftm[1:-1],
            thetas[1:-1],
            L,
            spin,
            nside,
            sampling,
            reality,
            None,
            L0,
        )
    else:
        flm = otf.forward_latitudinal_step(
            ftm, thetas, L, spin, nside, sampling, reality, None, L0
        )

    # Include both pole singularities explicitly
    if samples.includes_both_poles(sampling):
        flm[L0:, L - 1 + spin] += (-1) ** abs(np.arange(L0, L) - spin) * ftm[
            -1, L - 1 + spin + m_offset
        ]
        flm[L0:, L - 1 - spin] += ftm[0, L - 1 - spin + m_offset]

    # Apply harmonic normalisation
    flm[L0:] = np.einsum(
        "lm,l->lm", flm[L0:], np.sqrt((2 * np.arange(L0, L) + 1) / (4 * np.pi))
    )

    # Mirror to complete hermitian conjugate: at spin 0 the coefficients m < 0 of a
    # real signal follow from those m > 0, and at other spins they were computed
    if reality and spin == 0:
        m_conj = (-1) ** (np.arange(1, L) % 2)
        flm[..., :m_start_ind] = np.flip(
            m_conj * np.conj(flm[..., m_start_ind + 1 :]), axis=-1
        )

    # Enforce spin condition explicitly
    flm[: max(abs(spin), L_lower)] = 0.0

    return flm * (-1) ** spin


def forward_jax(
    f: jnp.ndarray,
    L: int,
    spin: int = 0,
    nside: int = None,
    sampling: str = "mw",
    reality: bool = False,
    precomps: list = None,
    spmd: bool = False,
    L_lower: int = 0,
    use_cuda_custom_primitive: bool = False,
    n_gauss: int = None,
) -> jnp.ndarray:
    r"""
    Compute the forward spin-spherical harmonic transform (JAX).

    Uses separation of variables and exploits the Price & McEwen recursion for accelerated
    and numerically stable Wiger-d on-the-fly recursions. The memory overhead for this
    function is theoretically :math:`\mathcal{O}(L^2)`. This is a JAX implementation of
    :func:`~forward_numpy`.

    Warning:
        On the reduced Gaussian grids ("octahedral", "reduced_gaussian") ring :math:`t`
        gives only the orders :math:`|m| \leq` `m_max[t]` of
        :func:`~s2fft.sampling.s2_samples.m_max_reduced_gaussian`, as ECMWF's ectrans
        does, so the transform is exact only where `m_max[t]` = L - 1 on every ring and
        :math:`2N \geq L`.

    Note:
        On the two-core CPUs of the GitHub workflow runners, the concurrent ring FFTs
        of the reduced Gaussian grids can occupy every thread of XLA's CPU thread pool
        and deadlock, as in the Wigner transform on N320. Setting the environment
        variable ``XLA_FLAGS=--xla_cpu_multi_thread_eigen=false`` before starting Python
        avoids the deadlock.

    Args:
        f (jnp.ndarray): Signal on the sphere

        L (int): Harmonic band-limit.

        spin (int, optional): Harmonic spin. Defaults to 0.

        nside (int, optional): HEALPix Nside resolution parameter.  Only required
            if sampling="healpix".  Defaults to None.

        sampling (str, optional): Sampling scheme.  Supported sampling schemes include
            {"mw", "mwss", "dh", "gl", "healpix", "cc", "f2", "octahedral",
            "reduced_gaussian"}.  Defaults to "mw".

        reality (bool, optional): Whether the signal on the sphere is real.  If so,
            conjugate symmetry is exploited to reduce computational costs.  Defaults to
            False.

        precomps (List[jnp.ndarray]): Deprecated and ignored, and passing it warns: the
            recursions evaluate their starting values and coefficients on the fly, so
            arrays passed here have no effect, and gradients with respect to them are
            zero. It will be removed in a future release.

        spmd (bool, optional): Deprecated and ignored, and passing True warns: the
            transform runs on one device. It will be removed in a future release.
            Defaults to False.

        L_lower (int, optional): Harmonic lower-bound. Transform will only be computed
            for :math:`\texttt{L_lower} \leq \ell < \texttt{L}`. Defaults to 0.

        use_cuda_custom_primitive (bool, optional): Whether to use a custom CUDA
            primitive for computing the fast Fourier transforms of the rings when
            running on a CUDA compatible GPU device. Using a custom primitive reduces
            long compilation times when just-in-time compiling. Implemented for
            `sampling = "healpix"`, and coming soon for "octahedral" and
            "reduced_gaussian". Defaults to `False`.

        n_gauss (int, optional): Gaussian grid number :math:`N`, the number of
            :math:`\theta` rings between a pole and the equator.  Only required if
            sampling="octahedral" or "reduced_gaussian".  Defaults to None.

    Returns:
        jnp.ndarray: Spherical harmonic coefficients

    Raises:
        RuntimeError: If JAX's 64-bit floats are disabled (``jax_enable_x64``), which
            the Wigner-d recursion needs.

        NotImplementedError: If `use_cuda_custom_primitive` is set with sampling
            "octahedral" or "reduced_gaussian".

    """
    if spmd:
        warn_spmd_deprecated()
    if precomps is not None:
        warn_precomps_deprecated()
    return _forward_jax(
        f,
        L,
        spin,
        nside,
        sampling,
        reality,
        L_lower,
        use_cuda_custom_primitive,
        n_gauss,
    )


@partial(jit, static_argnums=(1, 3, 4, 5, 6, 7, 8))
def _forward_jax(
    f,
    L,
    spin,
    nside,
    sampling,
    reality,
    L_lower,
    use_cuda_custom_primitive,
    n_gauss,
):
    """Implementation of :func:`forward_jax`, jitted, without its deprecated arguments."""
    # Resample mw onto mwss and double resolution of both
    if sampling.lower() == "mw":
        f = resampling_jax.mw_to_mwss(f, L, spin)
    if sampling.lower() in ["mw", "mwss"]:
        sampling = "mwss"
        f = resampling_jax.upsample_by_two_mwss(f, L, spin)
        thetas = samples.thetas(2 * L, sampling)
    else:
        thetas = samples.thetas(L, sampling, nside, n_gauss)

    # Define latitudinal sample positions and Fourier offsets
    weights = quadrature_jax.quad_weights_transform(L, sampling, nside, n_gauss)
    m_offset = samples.m_offset(L, sampling)
    m_start_ind = L - 1 if reality else 0

    # Perform longitundal Fast Fourier Transforms
    if sampling.lower() == "healpix":
        if use_cuda_custom_primitive:
            ftm = hp.healpix_fft(f, L, nside, "cuda", reality)
        else:
            ftm = hp.healpix_fft(f, L, nside, "jax", reality)
    elif samples.is_reduced_gaussian(sampling):
        if use_cuda_custom_primitive:
            raise NotImplementedError(
                f"The custom CUDA primitive for sampling={sampling} is coming soon."
            )
        ftm = rg.reduced_gaussian_fft_jax(f, L, sampling, n_gauss)
    else:
        if reality:
            t = jnp.fft.rfft(jnp.real(f), axis=1, norm="backward")
            if m_offset != 0:
                t = t[:, :-1]
            ftm = jnp.zeros_like(f).astype(jnp.complex128)
            ftm = ftm.at[:, L - 1 + m_offset :].set(t)
        else:
            ftm = jnp.fft.fftshift(jnp.fft.fft(f, axis=1, norm="backward"), axes=1)

    # Apply quadrature weights
    ftm = jnp.einsum("tm,t->tm", ftm, weights, optimize=True)

    # Correct healpix theta row offsets
    if sampling.lower() == "healpix":
        phase_shifts = hp.ring_phase_shifts_hp_jax(L, nside, True, reality)
        ftm = ftm.at[:, m_start_ind + m_offset :].multiply(phase_shifts)

    # For a real signal the columns m < 0 of ftm are the conjugates of those m > 0.
    # They are not used at spin 0, but are at other spins.
    if reality:
        ftm = ftm.at[:, m_offset : L - 1 + m_offset].set(
            jnp.flip(jnp.conj(ftm[:, L + m_offset :]), axis=-1)
        )

    # Perform latitudinal wigner-d recursions via custom JAX primitive.
    # The primitive registers transpose, JVP and vmap rules so that grad,
    # vmap, and their compositions all work without falling back to the
    # generic ``custom_vjp`` machinery.
    flm = ftm_flm_prim.ftm_to_flm(
        ftm,
        thetas,
        L=L,
        spin=spin,
        nside=nside,
        sampling=sampling,
        reality=reality,
        spmd=False,
        L_lower=L_lower,
    )

    # Apply harmonic normalisation
    flm = flm.at[L_lower:].set(
        jnp.einsum(
            "lm,l->lm",
            flm[L_lower:],
            jnp.sqrt((2 * jnp.arange(L_lower, L) + 1) / (4 * jnp.pi)),
            optimize=True,
        )
    )

    # Hermitian conjugate symmetry: at spin 0 the coefficients m < 0 of a real signal
    # follow from those m > 0, and at other spins they were computed
    if reality:
        flm = flm.at[..., :m_start_ind].set(
            jnp.where(
                spin == 0,
                jnp.flip(
                    (-1) ** (jnp.arange(1, L) % 2)
                    * jnp.conj(flm[..., m_start_ind + 1 :]),
                    axis=-1,
                ),
                flm[..., :m_start_ind],
            )
        )

    # Enforce spin condition explicitly.
    indices = jnp.repeat(jnp.expand_dims(jnp.arange(L), -1), 2 * L - 1, axis=-1)
    flm = jnp.where(indices < abs(spin), jnp.zeros_like(flm), flm[..., :])

    return flm * (-1) ** jnp.abs(spin)


forward_torch = torch_wrapper.wrap_as_torch_function(forward_jax)


_inverse_functions = {
    "numpy": inverse_numpy,
    "jax": inverse_jax,
    "jax_cuda": partial(inverse_jax, use_cuda_custom_primitive=True),
    "jax_ssht": c_sph.ssht_inverse,
    "jax_healpy": c_sph.healpy_inverse,
    "torch": inverse_torch,
}

_forward_functions = {
    "numpy": forward_numpy,
    "jax": forward_jax,
    "jax_cuda": partial(forward_jax, use_cuda_custom_primitive=True),
    "jax_ssht": c_sph.ssht_forward,
    "jax_healpy": c_sph.healpy_forward,
    "torch": forward_torch,
}
