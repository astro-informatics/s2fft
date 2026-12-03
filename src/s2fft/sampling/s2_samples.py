import numpy as np

# Number of phi samples on each ring of the classic reduced Gaussian grid N320, from the
# north pole to the equator; the southern rings mirror them. From ECMWF's Atlas library,
# src/atlas/grid/detail/pl/classic_gaussian/N320.cc at commit 695fd13a, (C) Copyright
# 2013 ECMWF, licensed under the Apache Licence Version 2.0.
# fmt: off
N320_NPHI_NORTH = np.array([
    18, 25, 36, 40, 45, 50, 60, 64, 72, 72, 75, 81, 90, 96, 100, 108, 120, 120, 125,
    135, 144, 144, 150, 160, 180, 180, 180, 192, 192, 200, 216, 216, 216, 225, 240, 240,
    240, 250, 256, 270, 270, 288, 288, 288, 300, 300, 320, 320, 320, 324, 360, 360, 360,
    360, 360, 360, 375, 375, 384, 384, 400, 400, 405, 432, 432, 432, 432, 450, 450, 450,
    480, 480, 480, 480, 480, 486, 500, 500, 500, 512, 512, 540, 540, 540, 540, 540, 576,
    576, 576, 576, 576, 576, 600, 600, 600, 600, 640, 640, 640, 640, 640, 640, 640, 648,
    648, 675, 675, 675, 675, 720, 720, 720, 720, 720, 720, 720, 720, 720, 729, 750, 750,
    750, 750, 768, 768, 768, 768, 800, 800, 800, 800, 800, 800, 810, 810, 864, 864, 864,
    864, 864, 864, 864, 864, 864, 864, 864, 900, 900, 900, 900, 900, 900, 900, 900, 960,
    960, 960, 960, 960, 960, 960, 960, 960, 960, 960, 960, 960, 960, 972, 972, 1000,
    1000, 1000, 1000, 1000, 1000, 1000, 1000, 1024, 1024, 1024, 1024, 1024, 1024, 1080,
    1080, 1080, 1080, 1080, 1080, 1080, 1080, 1080, 1080, 1080, 1080, 1080, 1080, 1125,
    1125, 1125, 1125, 1125, 1125, 1125, 1125, 1125, 1125, 1125, 1125, 1125, 1125, 1152,
    1152, 1152, 1152, 1152, 1152, 1152, 1152, 1152, 1200, 1200, 1200, 1200, 1200, 1200,
    1200, 1200, 1200, 1200, 1200, 1200, 1200, 1200, 1200, 1200, 1200, 1200, 1215, 1215,
    1215, 1215, 1215, 1215, 1215, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280,
    1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280,
    1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280,
    1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280,
    1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280,
    1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280, 1280,
])
# fmt: on


def ntheta(
    L: int = None, sampling: str = "mw", nside: int = None, n_gauss: int = None
) -> int:
    r"""
    Number of :math:`\theta` samples for sampling scheme at specified resolution.

    Args:
        L (int, optional): Harmonic band-limit.  Required if sampling not healpix.
            Defaults to None.

        sampling (str, optional): Sampling scheme.  Supported sampling schemes include
            {"mw", "mwss", "dh", "gl", "healpix", "cc", "f2", "octahedral",
            "reduced_gaussian"}.  Defaults to "mw".

        nside (int, optional): HEALPix Nside resolution parameter.  Only required
            if sampling="healpix".  Defaults to None.

        n_gauss (int, optional): Gaussian grid number :math:`N`, the number of
            :math:`\theta` rings between a pole and the equator.  Only required if
            sampling="octahedral" or "reduced_gaussian".  Defaults to None.

    Raises:
        ValueError: L not specified when sampling not healpix.

        ValueError: HEALPix sampling set but nside not specified.

        ValueError: Sampling scheme not supported.

        ValueError: Using any non-HEALPix sampling scheme with L < 1.

        ValueError: Using Clenshaw-Curtis sampling scheme with L < 2.

    Returns:
        int: Number of :math:`\theta` samples of sampling scheme at given resolution.

    """
    if sampling.lower() != "healpix" and L is None:
        raise ValueError(
            f"Sampling scheme sampling={sampling} with L={L} not supported"
        )
    elif sampling.lower() != "healpix" and L < 1:
        raise ValueError(
            f"Sampling scheme sampling={sampling} requires bandlimit L >= 1"
        )

    if sampling.lower() in ("mw", "gl"):
        return L

    elif sampling.lower() == "f2":
        return 2 * L - 1

    elif sampling.lower() == "mwss":
        return L + 1

    elif sampling.lower() == "cc":
        if L < 2:
            raise ValueError("Sampling scheme sampling='cc' requires at least L=2")
        return 2 * L - 1

    elif sampling.lower() == "dh":
        return 2 * L

    elif sampling.lower() == "healpix":
        if nside is None:
            raise ValueError(
                f"Sampling scheme sampling={sampling} with nside={nside} not supported"
            )

        return 4 * nside - 1

    elif is_reduced_gaussian(sampling):
        return nphi_reduced_gaussian(sampling, n_gauss).size

    else:
        raise ValueError(f"Sampling scheme sampling={sampling} not supported")


def ntheta_extension(L: int, sampling: str = "mw") -> int:
    r"""
    Number of :math:`\theta` samples for MW/MWSS sampling when extended to
    :math:`2\pi`.

    Args:
        L (int): Harmonic band-limit.

        sampling (str, optional): Sampling scheme.  Supported sampling schemes include
            {"mw", "mwss"}.  Defaults to "mw".

    Raises:
        ValueError: Sampling scheme other than MW/MWSS.

    Returns:
        int: Number of :math:`\theta` samples when extended to :math:`2\pi`.

    """
    if sampling.lower() == "mw":
        return 2 * L - 1

    elif sampling.lower() == "mwss":
        return 2 * L

    else:
        raise ValueError(
            f"Sampling scheme sampling={sampling} does not support periodic extension"
        )


def nphi_equiang(L: int, sampling: str = "mw") -> int:
    r"""
    Number of :math:`\phi` samples for equiangular sampling scheme at specified
    resolution.

    Number of samples is independent of :math:`\theta` since equiangular sampling
    scheme.

    Args:
        L (int): Harmonic band-limit.

        sampling (str, optional): Sampling scheme.  Supported sampling schemes include
            {"mw", "mwss", "dh", "gl", "cc", "f2"}.  Defaults to "mw".

    Raises:
        ValueError: HEALPix sampling scheme.

        ValueError: Unknown sampling scheme.

    Returns:
        int: Number of :math:`\phi` samples.

    """
    if sampling.lower() in ("mw", "dh", "gl"):
        return 2 * L - 1

    elif sampling.lower() in ("mwss", "cc", "f2"):
        return 2 * L

    elif sampling.lower() == "healpix":
        raise ValueError(f"Sampling scheme sampling={sampling} not supported")

    else:
        raise ValueError(f"Sampling scheme sampling={sampling} not supported")

    return 1


def m_offset(L: int, sampling: str) -> int:
    """
    Offset for `m` index into intermediate `ftm` array.

    Accounts for parity of number of longitudinal samples `n_phi` and whether this
    corresponds to an oversampling in `phi` axis.

    Args:
        L (int): Harmonic band-limit.

        sampling (str): Sampling scheme.  Supported sampling schemes include
            {"mw", "mwss", "dh", "gl", "healpix", "cc", "f2", "octahedral",
            "reduced_gaussian"}.

    Returns:
        Integer binary (0/1) offset.

    """
    if is_reduced_gaussian(sampling):
        return 0
    return (
        1 if sampling.lower() == "healpix" or nphi_equiang(L, sampling) % 2 == 0 else 0
    )


def includes_south_pole(sampling: str) -> bool:
    """
    Whether the sampling scheme includes the south-pole (`θ = π`), which is assumed
    to be the last θ sample.

    The Wigner-d function recursions used in the latitudinal step are singular at the
    poles, with coefficients diverging as `sin θ → 0`, so pole samples cannot be
    evaluated within the recursion. The transforms handle the poles separately, with
    at `θ = π` only the `m = spin` harmonic coefficients contributing, and these
    have a closed form.

    Args:
        sampling (str): Sampling scheme.

    Returns:
        Boolean value.

    """
    return sampling.lower() in ("mw", "mwss", "cc")


def includes_north_pole(sampling: str) -> bool:
    """
    Whether the sampling scheme includes the north-pole (`θ = 0`), which is assumed
    to be the first θ sample.

    The Wigner-d function recursions used in the latitudinal step are singular at the
    poles, with coefficients diverging as `sin θ → 0`, so pole samples cannot be
    evaluated within the recursion. The transforms handle the poles separately, with
    at `θ = 0` only the `m = -spin` harmonic coefficients contributing, and these
    have a closed form.

    Args:
        sampling (str): Sampling scheme.

    Returns:
        Boolean value.

    """
    return sampling.lower() in ("mwss", "cc")


def includes_both_poles(sampling: str) -> bool:
    """
    Whether the sampling scheme includes both the south-pole (`θ = π`) and north-pole
    (`θ = 0`), which are assumed to be respectively the last and first θ samples.

    The Wigner-d function recursions used in the latitudinal step are singular at the
    poles, with coefficients diverging as `sin θ → 0`, so pole samples cannot be
    evaluated within the recursion. The transforms handle the poles separately, with
    at `θ = 0` / `θ = π` only the `m = -spin` / `m = spin` harmonic coefficients
    contributing, and these have a closed form.

    Args:
        sampling (str): Sampling scheme.

    Returns:
        Boolean value.

    """
    return includes_south_pole(sampling) and includes_north_pole(sampling)


def is_equiangular_in_theta(sampling: str) -> bool:
    """
    Whether the sampling scheme has θ samples which are uniformly spaced.
    This allows FFT-based construction of the Wigner-d kernels via the Fourier
    decomposition of Wigner-d functions and a periodic extension in θ.

    Args:
        sampling (str): Sampling scheme.

    Returns:
        Boolean value.

    """
    return sampling.lower() in ("mw", "mwss", "dh", "cc", "f2")


def is_reduced_gaussian(sampling: str) -> bool:
    """
    Whether the sampling scheme is a reduced Gaussian grid: Gauss-Legendre rings in θ
    whose number of φ samples decreases towards the poles. Both the octahedral grids
    and the classic reduced Gaussian grids of ECMWF are reduced Gaussian grids.

    Args:
        sampling (str): Sampling scheme.

    Returns:
        Boolean value.

    """
    return sampling.lower() in ("octahedral", "reduced_gaussian")


def ftm_shape(L: int, sampling: str = "mw", nside: int = None) -> tuple[int, int]:
    r"""
    Shape of intermediate array, before/after latitudinal step.

    Args:
        L (int): Harmonic band-limit.

        sampling (str, optional): Sampling scheme.  Supported sampling schemes include
            {"mw", "mwss", "dh", "gl", "healpix", "cc", "f2"}.  Defaults to "mw".

        nside (int, optional): HEALPix Nside resolution parameter.

    Raises:
        ValueError: Unknown sampling scheme.

    Returns:
        Tuple[int,int]: Shape of ftm array, i.e. :math:`[n_{\theta}, n_{\phi}]`. Note
        that here "healpix" defaults to :math:`2L = 4nside` phi samples for ftm.

    """
    if sampling.lower() == "healpix":
        return ntheta(L, sampling, nside), 2 * L

    elif sampling.lower() in ["mw", "dh", "gl", "mwss", "cc", "f2"]:
        return ntheta(L, sampling, nside), nphi_equiang(L, sampling)

    else:
        raise ValueError(f"Sampling scheme sampling={sampling} not supported")

    return 1


def nphi_equitorial_band(nside: int) -> int:
    r"""
    Number of :math:`\phi` samples within the equitorial band for
    HEALPix sampling scheme.

    Args:
        nside (int, optional): HEALPix Nside resolution parameter.

    Returns:
        int: Number of :math:`\phi` samples.

    """
    return 4 * nside


def nphi_ring(t: int, nside: int = None) -> int:
    r"""
    Number of :math:`\phi` samples for HEALPix sampling on given :math:`\theta`
    ring.

    Args:
        t (int): Index of HEALPix :math:`\theta` ring.

        nside (int, optional): HEALPix Nside resolution parameter.

    Raises:
        ValueError: Invalid ring index given nside.

    Returns:
        int: Number of :math:`\phi` samples on given :math:`\theta` ring.

    """
    if (t >= 0) and (t < nside - 1):
        return 4 * (t + 1)

    elif (t >= nside - 1) and (t <= 3 * nside - 1):
        return 4 * nside

    elif (t > 3 * nside - 1) and (t <= 4 * nside - 2):
        return 4 * (4 * nside - t - 1)

    else:
        raise ValueError(f"Ring t={t} not contained by nside={nside}")


def nphi_reduced_gaussian(sampling: str, n_gauss: int) -> np.ndarray:
    r"""
    Number of :math:`\phi` samples on each :math:`\theta` ring of a reduced Gaussian
    grid, from north to south.

    The grid has :math:`2N` Gauss-Legendre rings, for :math:`N` = `n_gauss` rings
    between a pole and the equator. On the octahedral grid O\ :math:`N`, ring
    :math:`i = 1, \dots, N` counted from the nearest pole has :math:`4i + 16` samples,
    as in ECMWF's ectrans (``parse_grid`` in ``src/programs/ectrans-benchmark.F90``).
    The classic reduced Gaussian grid is supported for N320 only, with the ring sizes
    of :data:`N320_NPHI_NORTH`. The southern rings mirror the northern ones.

    Args:
        sampling (str): Sampling scheme, "octahedral" or "reduced_gaussian".

        n_gauss (int): Gaussian grid number :math:`N`, the number of :math:`\theta`
            rings between a pole and the equator.

    Raises:
        ValueError: Sampling scheme and n_gauss not supported.

    Returns:
        np.ndarray: Number of :math:`\phi` samples on each :math:`\theta` ring.

    """
    if sampling.lower() == "octahedral" and n_gauss is not None and n_gauss >= 1:
        north = 4 * np.arange(1, n_gauss + 1) + 16
    elif sampling.lower() == "reduced_gaussian" and n_gauss == 320:
        north = N320_NPHI_NORTH
    else:
        raise ValueError(
            f"Sampling scheme sampling={sampling} with n_gauss={n_gauss} not supported"
        )
    return np.concatenate((north, north[::-1]))


def m_max_reduced_gaussian(L: int, sampling: str, n_gauss: int) -> np.ndarray:
    r"""
    Highest order :math:`|m|` kept on each :math:`\theta` ring of a reduced Gaussian
    grid, from north to south.

    On ring :math:`t` the transforms keep the orders :math:`|m| \leq` `m_max[t]` and
    drop the others, in both directions, as ECMWF's ectrans does with its cut-off
    wavenumbers NMEN. The rule is that of ectrans' SETUP_GEOM
    (``src/trans/common/internal/setup_geom_mod.F90``, lines 44-78 at release 1.6.0),
    for the truncation NSMAX = L - 1 on the 2N rings: linear, quadratic or cubic
    according to NSMAX. It gives `m_max[t]` :math:`\leq (n_{\phi, t} - 1) / 2`, so no
    kept order aliases onto another on the ring.

    Args:
        L (int): Harmonic band-limit.

        sampling (str): Sampling scheme, "octahedral" or "reduced_gaussian".

        n_gauss (int): Gaussian grid number :math:`N`, the number of :math:`\theta`
            rings between a pole and the equator.

    Returns:
        np.ndarray: Highest order :math:`|m|` kept on each :math:`\theta` ring.

    """
    nphi = nphi_reduced_gaussian(sampling, n_gauss)
    nsmax = L - 1
    ndgl = nphi.size
    ndgnh = (ndgl + 1) // 2
    nsmaxlin = ndgl - 1
    # Sine of the latitude of the rings, north to south: the Gauss-Legendre nodes,
    # which numpy makes symmetric about the equator, as ectrans does (sugaw_mod.F90)
    mu = np.flip(np.polynomial.legendre.leggauss(ndgl)[0])
    # Squared cosine of the latitude, computed as ectrans does (suleg_mod.F90:386-389)
    r1mu2 = np.cos(np.arcsin(mu)) ** 2
    if nsmax >= nsmaxlin or np.all(nphi == nphi.max()):
        # Linear or full grid
        return np.minimum(nsmax, (nphi - 1) // 2)
    if nsmax >= ndgl * 2 // 3 - 1:
        # Quadratic grid, the integer division coming before the product with r1mu2
        cut = ((nphi - 1) / (2.0 + 3 * (nsmaxlin - nsmax) // ndgl * r1mu2)).astype(int)
    else:
        # Cubic grid
        cut = ((nphi - 1) / (2.0 + r1mu2)).astype(int) - 1
    # Orders kept never decrease from either pole to the equator
    m_max = np.empty(ndgl, dtype=int)
    m_max[0] = min(nsmax, cut[0])
    for t in range(1, ndgnh):
        m_max[t] = min(nsmax, max(m_max[t - 1], cut[t]))
    m_max[-1] = min(nsmax, cut[-1])
    for t in range(ndgl - 2, ndgnh - 1, -1):
        m_max[t] = min(nsmax, max(m_max[t + 1], cut[t]))
    return m_max


def thetas(
    L: int = None, sampling: str = "mw", nside: int = None, n_gauss: int = None
) -> np.ndarray:
    r"""
    Compute :math:`\theta` samples for given sampling scheme.

    Args:
        L (int, optional): Harmonic band-limit.  Required if sampling not healpix.
            Defaults to None.

        sampling (str, optional): Sampling scheme.  Supported sampling schemes include
            {"mw", "mwss", "dh", "gl", "healpix", "cc", "f2", "octahedral",
            "reduced_gaussian"}.  Defaults to "mw".

        nside (int, optional): HEALPix Nside resolution parameter.  Only required
            if sampling="healpix".  Defaults to None.

        n_gauss (int, optional): Gaussian grid number :math:`N`, the number of
            :math:`\theta` rings between a pole and the equator.  Only required if
            sampling="octahedral" or "reduced_gaussian".  Defaults to None.

    Returns:
        np.ndarray: Array of :math:`\theta` samples for given sampling scheme.

    """
    # The rings of a reduced Gaussian grid are those of GL sampling with 2N rings
    if sampling.lower() == "gl" or is_reduced_gaussian(sampling):
        return np.flip(
            np.arccos(
                np.polynomial.legendre.leggauss(ntheta(L, sampling, nside, n_gauss))[0]
            )
        )

    t = np.arange(0, ntheta(L=L, sampling=sampling, nside=nside)).astype(np.float64)

    return t2theta(t, L, sampling, nside)


def t2theta(
    t: int, L: int = None, sampling: str = "mw", nside: int = None
) -> np.ndarray:
    r"""
    Convert index to :math:`\theta` angle for sampling scheme.

    Args:
        t (int): :math:`\theta` index.

        L (int, optional): Harmonic band-limit.  Required if sampling not healpix.
            Defaults to None.

        sampling (str, optional): Sampling scheme.  Supported sampling schemes include
            {"mw", "mwss", "dh", "gl", "healpix", "cc", "f2"}.  Defaults to "mw".

        nside (int, optional): HEALPix Nside resolution parameter.  Only required
            if sampling="healpix".  Defaults to None.

    Raises:
        ValueError: L not specified when sampling not healpix.

        ValueError: HEALPix sampling set but nside not specified.

        ValueError: Sampling scheme not supported.

    Returns:
        np.ndarray: :math:`\theta` angle(s) for passed index or indices.

    """
    if sampling.lower() != "healpix" and L is None:
        raise ValueError(
            f"Sampling scheme sampling={sampling} with L={L} not supported"
        )

    if sampling.lower() == "mw":
        return (2 * t + 1) * np.pi / (2 * ntheta(L, sampling) - 1)

    elif sampling.lower() == "f2":
        return (t + 1) * np.pi / (ntheta(L, sampling) + 1)

    elif sampling.lower() in ("mwss", "cc"):
        return t * np.pi / (ntheta(L, sampling) - 1)

    elif sampling.lower() == "dh":
        return (2 * t + 1) * np.pi / (2 * ntheta(L, sampling))

    elif sampling.lower() == "healpix":
        if nside is None:
            raise ValueError(
                f"Sampling scheme sampling={sampling} with nside={nside} not supported"
            )

        return _t2theta_healpix(t, nside)

    else:
        raise ValueError(f"Sampling scheme sampling={sampling} not supported")


def _t2theta_healpix(t: int, nside: int) -> np.ndarray:
    r"""
    Convert (ring) index to :math:`\theta` angle for HEALPix sampling scheme.

    Args:
        t (int): :math:`\theta` index.

        nside (int): HEALPix Nside resolution parameter.

    Returns:
        np.ndarray: :math:`\theta` angle(s) for passed HEALPix (ring) index or indices.

    """
    z = np.zeros_like(t)
    z[t < nside - 1] = 1 - (t[t < nside - 1] + 1) ** 2 / (3 * nside**2)

    z[(t >= nside - 1) & (t <= 3 * nside - 1)] = 4 / 3 - 2 * (
        t[(t >= nside - 1) & (t <= 3 * nside - 1)] + 1
    ) / (3 * nside)

    z[(t > 3 * nside - 1) & (t <= 4 * nside - 2)] = (
        4 * nside - 1 - t[(t > 3 * nside - 1) & (t <= 4 * nside - 2)]
    ) ** 2 / (3 * nside**2) - 1

    return np.arccos(z)


def phis_ring(t: int, nside: int) -> np.ndarray:
    r"""
    Compute :math:`\phi` samples for given :math:`\theta` HEALPix ring.

    Args:
        t (int): :math:`\theta` index.

        nside (int): HEALPix Nside resolution parameter.

    Returns:
        np.ndarray: :math:`\phi` angles.

    """
    p = np.arange(0, nphi_ring(t, nside)).astype(np.float64)

    return p2phi_ring(t, p, nside)


def p2phi_ring(t: int, p: int, nside: int) -> np.ndarray:
    r"""
    Convert index to :math:`\phi` angle for HEALPix for given :math:`\theta` ring.

    Args:
        t (int): :math:`\theta` index of ring.

        p (int): :math:`\phi` index within ring.

        nside (int): HEALPix Nside resolution parameter.

    Returns:
        np.ndarray: :math:`\phi` angle.

    """
    shift = 1 / 2
    if (t + 1 >= nside) & (t + 1 <= 3 * nside):
        shift *= (t - nside + 2) % 2
        factor = np.pi / (2 * nside)
        return factor * (p + shift)
    elif t + 1 > 3 * nside:
        factor = np.pi / (2 * (4 * nside - t - 1))
    else:
        factor = np.pi / (2 * (t + 1))
    return factor * (p + shift)


def phis_ring_reduced_gaussian(t: int, sampling: str, n_gauss: int) -> np.ndarray:
    r"""
    Compute :math:`\phi` samples for given :math:`\theta` ring of a reduced Gaussian
    grid. The first sample of every ring is at :math:`\phi = 0`.

    Args:
        t (int): :math:`\theta` index of ring, from north to south.

        sampling (str): Sampling scheme, "octahedral" or "reduced_gaussian".

        n_gauss (int): Gaussian grid number :math:`N`, the number of :math:`\theta`
            rings between a pole and the equator.

    Returns:
        np.ndarray: :math:`\phi` angles.

    """
    nphi = nphi_reduced_gaussian(sampling, n_gauss)[t]
    return 2 * np.pi * np.arange(nphi) / nphi


def phis_equiang(L: int, sampling: str = "mw") -> np.ndarray:
    r"""
    Compute :math:`\phi` samples for equiangular sampling scheme.

    Args:
        L (int, optional): Harmonic band-limit.

        sampling (str, optional): Sampling scheme.  Supported equiangular sampling
            schemes include {"mw", "mwss", "dh", "gl", "cc", "f2"}.  Defaults to "mw".

    Returns:
        np.ndarray: Array of :math:`\phi` samples for given sampling scheme.

    """
    p = np.arange(0, nphi_equiang(L, sampling))

    return p2phi_equiang(L, p, sampling)


def p2phi_equiang(L: int, p: int, sampling: str = "mw") -> np.ndarray:
    r"""
    Convert index to :math:`\phi` angle for sampling scheme.

    Args:
        L (int, optional): Harmonic band-limit.

        p (int): :math:`\phi` index.

        sampling (str, optional): Sampling scheme.  Supported equiangular sampling
            schemes include {"mw", "mwss", "dh", "gl", "cc", "f2"}.  Defaults to "mw".

    Raises:
        ValueError: HEALPix sampling not support (only equiangular schemes supported).

        ValueError: Unknown sampling scheme.

    Returns:
        np.ndarray: :math:`\phi` sample(s) for given sampling scheme.

    """
    if sampling.lower() in ["mw", "gl", "dh", "mwss", "cc", "f2"]:
        return 2 * p * np.pi / nphi_equiang(L, sampling)
    else:
        raise ValueError(f"Sampling scheme sampling={sampling} not supported")


def ring_phase_shift_hp(
    L: int,
    t: int,
    nside: int,
    forward: bool = False,
    reality: bool = False,
) -> np.ndarray:
    r"""
    Generates a phase shift vector for HEALPix for a given :math:`\theta` ring.

    Args:
        L (int, optional): Harmonic band-limit.

        t (int): :math:`\theta` index of ring.

        nside (int): HEALPix Nside resolution parameter.

        forward (bool, optional): Whether to provide forward or inverse shift.
            Defaults to False.

        reality (bool, optional): Whether the signal on the sphere is real.  If so,
            conjugate symmetry is exploited to reduce computational costs.
            Defaults to False.

    Returns:
        np.ndarray: Vector of phase shifts with shape :math:`[2L-1]`.

    """
    phi_offset = p2phi_ring(t, 0, nside)
    sign = -1 if forward else 1
    m_start_ind = 0 if reality else -L + 1
    return np.exp(sign * 1j * np.arange(m_start_ind, L) * phi_offset)


def f_shape(
    L: int = None, sampling: str = "mw", nside: int = None, n_gauss: int = None
) -> tuple[int]:
    r"""
    Shape of spherical signal.

    Args:
        L (int, optional): Harmonic band-limit.

        sampling (str, optional): Sampling scheme.  Supported sampling schemes include
            {"mw", "mwss", "dh", "gl", "healpix", "cc", "f2", "octahedral",
            "reduced_gaussian"}.  Defaults to "mw".

        nside (int, optional): HEALPix Nside resolution parameter.  Only required
            if sampling="healpix".  Defaults to None.

        n_gauss (int, optional): Gaussian grid number :math:`N`, the number of
            :math:`\theta` rings between a pole and the equator.  Only required if
            sampling="octahedral" or "reduced_gaussian".  Defaults to None.

    Returns:
        Tuple[int]: Pixel-space array dimensions with shape :math:`[n_{\theta}, n_{\phi}]`.
        Note that "healpix" is instead indexed by a 1D array, with standard conventions,
        and "octahedral" and "reduced_gaussian" by a 1D array of the rings from north
        to south, each from :math:`\phi = 0`.

    """
    if sampling.lower() != "healpix" and L is None:
        raise ValueError(
            f"Sampling scheme sampling={sampling} with L={L} not supported"
        )

    if sampling.lower() == "healpix" and nside is None:
        raise ValueError(
            f"Sampling scheme sampling={sampling} with nside={nside} not supported"
        )

    if sampling.lower() == "healpix":
        return (12 * nside**2,)

    elif is_reduced_gaussian(sampling):
        return (int(nphi_reduced_gaussian(sampling, n_gauss).sum()),)

    else:
        return ntheta(L, sampling), nphi_equiang(L, sampling)


def flm_shape(L: int) -> tuple[int, int]:
    r"""
    Standard shape of harmonic coefficients.

    Args:
        L (int, optional): Harmonic band-limit.

    Returns:
        Tuple[int]: Sampling array shape, with indexing :math:`[\ell, m]`.

    """
    return L, 2 * L - 1


def elm2ind(el: int, m: int) -> int:
    r"""
    Convert from spherical harmonic 2D indexing of :math:`(\ell,m)` to 1D index.

    1D index is defined by `el**2 + el + m`.

    Warning:
        Note that 1D storage of spherical harmonic coefficients is *not* the default.

    Args:
        el (int): Harmonic degree :math:`\ell`.

        m (int): Harmonic order :math:`m`.

    Returns:
        int: Corresponding 1D index value.

    """
    return el**2 + el + m


def ind2elm(ind: int) -> tuple:
    r"""
    Convert from 1D spherical harmonic index to 2D index of :math:`(\ell,m)`.

    Warning:
        Note that 1D storage of spherical harmonic coefficients is *not* the default.

    Args:
        ind (int): 1D spherical harmonic index.

    Returns:
        tuple: `(el,m)` defining spherical harmonic degree and order.

    """
    el = np.floor(np.sqrt(ind))

    m = ind - el**2 - el

    return el, m


def ncoeff(L: int) -> int:
    """
    Number of spherical harmonic coefficients for given band-limit L.

    Args:
        L (int, optional): Harmonic band-limit.

    Returns:
        int: Number of spherical harmonic coefficients.

    """
    return elm2ind(L - 1, L - 1) + 1


def hp_ang2pix(nside: int, theta: float, phi: float) -> int:
    r"""
    Convert angles to HEALPix index for HEALPix ring ordering scheme.

    Args:
        nside (int): HEALPix Nside resolution parameter.

        theta (float): Spherical :math:`\theta` angle.

        phi (float): Spherical :math:`\phi` angle.

    Returns:
        int: HEALPix map index for ring ordering scheme.

    """
    z = np.cos(theta)

    return _hp_zphi2pix(nside, z, phi)


def _hp_zphi2pix(nside: int, z: float, phi: float) -> int:
    r"""
    Convert angles to HEALPix index for HEALPix ring ordering scheme, using
    :math:`z=\cos(\theta)`.

    Note:
        Translated function from HEALPix Java implementation.

    Args:
        nside (int): HEALPix Nside resolution parameter.

        z (float): Cosine of spherical :math:`\theta` angle, i.e. :math:`\cos(\theta)`.

        phi (float): Spherical :math:`\phi` angle.

    Returns:
        int: HEALPix map index for ring ordering scheme.

    """
    tt = 2 * phi / np.pi
    za = np.abs(z)
    nl2 = int(2 * nside)
    nl4 = int(4 * nside)
    ncap = int(nl2 * (nside - 1))
    npix = int(12 * nside**2)
    if za < 2 / 3:  # equatorial region
        jp = int(nside * (0.5 + tt - 0.75 * z))
        jm = int(nside * (0.5 + tt + 0.75 * z))

        ir = int(nside + 1 + jp - jm)
        kshift = 0
        if ir % 2 == 0:
            kshift = 1
        ip = int((jp + jm - nside + kshift + 1) / 2) + 1
        ipix1 = ncap + nl4 * (ir - 1) + ip

    else:  # North and South polar caps
        tp = tt - int(tt)
        tmp = np.sqrt(3.0 * (1.0 - za))
        jp = int(nside * tp * tmp)
        jm = int(nside * (1.0 - tp) * tmp)

        ir = jp + jm + 1
        ip = int(tt * ir) + 1
        if ip > 4 * ir:
            ip = ip - 4 * ir

        ipix1 = 2 * ir * (ir - 1) + ip
        if z <= 0.0:
            ipix1 = npix - 2 * ir * (ir + 1) + ip

    return ipix1 - 1


def hp_getidx(L: int, el: int, m: int) -> int:
    r"""
    Compute HEALPix harmonic index.

    Warning:
        Note that the harmonic band-limit `L` differs to the HEALPix :math`\ell_{\text{max}}` convention,
        where :math:`L = \ell_{\text{max}} + 1`.

    Args:
        L (int): Harmonic band-limit.

        el (int): Harmonic degree :math:`\ell`.

        m (int): Harmonic order :math:`m`.

    Returns:
        int: Corresponding index for RING ordered HEALPix.

    """
    return m * (2 * L - 1 - m) // 2 + el


def flm_2d_to_1d(flm_2d: np.ndarray, L: int) -> np.ndarray:
    r"""
    Convert from 2D indexed harmonic coefficients to 1D indexed coefficients.
    
    Note:
        Storage conventions for harmonic coefficients :math:`flm_{(\ell,m)}`, for 
        e.g. :math:`L = 3`, are as follows.

        .. math::

            \text{ 2D data format}:
                \begin{bmatrix}
                    0 & 0 & flm_{(0,0)} & 0 & 0 \\
                    0 & flm_{(1,-1)} & flm_{(1,0)} & flm_{(1,1)} & 0 \\
                    flm_{(2,-2)} & flm_{(2,-1)} & flm_{(2,0)} & flm_{(2,1)} & flm_{(2,2)}
                \end{bmatrix}
        
        .. math::

            \text{1D data format}:  [flm_{0,0}, flm_{1,-1}, flm_{1,0}, flm_{1,1}, \dots]

    Args:
        flm_2d (np.ndarray): 2D indexed harmonic coefficients.

        L (int): Harmonic band-limit.

    Returns:
        np.ndarray: 1D indexed harmonic coefficients.

    """
    flm_1d = np.zeros(ncoeff(L), dtype=np.complex128)

    if len(flm_2d.shape) != 2:
        if len(flm_2d.shape) == 1:
            raise ValueError("Flm is already 1D indexed")
        else:
            raise ValueError(
                f"Cannot convert flm of dimension {flm_2d.shape} to 1D indexing"
            )

    for el in range(L):
        for m in range(-el, el + 1):
            flm_1d[elm2ind(el, m)] = flm_2d[el, L - 1 + m]

    return flm_1d


def flm_1d_to_2d(flm_1d: np.ndarray, L: int) -> np.ndarray:
    r"""
    Convert from 1D indexed harmnonic coefficients to 2D indexed coefficients.
    
    Note:
        Storage conventions for harmonic coefficients :math:`flm_{(\ell,m)}`, for 
        e.g. :math:`L = 3`, are as follows.

        .. math::

            \text{ 2D data format}:
                \begin{bmatrix}
                    0 & 0 & flm_{(0,0)} & 0 & 0 \\
                    0 & flm_{(1,-1)} & flm_{(1,0)} & flm_{(1,1)} & 0 \\
                    flm_{(2,-2)} & flm_{(2,-1)} & flm_{(2,0)} & flm_{(2,1)} & flm_{(2,2)}
                \end{bmatrix}
        
        .. math::

            \text{1D data format}:  [flm_{0,0}, flm_{1,-1}, flm_{1,0}, flm_{1,1}, \dots]

    Args:
        flm_1d (np.ndarray): 1D indexed harmonic coefficients.

        L (int): Harmonic band-limit.

    Returns:
        np.ndarray: 2D indexed harmonic coefficients.

    """
    flm_2d = np.zeros(flm_shape(L), dtype=np.complex128)

    if len(flm_1d.shape) != 1:
        if len(flm_1d.shape) == 2:
            raise ValueError("Flm is already 2D indexed")
        else:
            raise ValueError(
                f"Cannot convert flm of dimension {flm_2d.shape} to 2D indexing"
            )

    for el in range(L):
        for m in range(-el, el + 1):
            flm_2d[el, L - 1 + m] = flm_1d[elm2ind(el, m)]

    return flm_2d


def flm_hp_to_2d(flm_hp: np.ndarray, L: int) -> np.ndarray:
    r"""
    Converts from HEALPix (healpy) indexed harmonic coefficients to 2D indexed
    coefficients.
    
    Notes:
        HEALPix implicitly assumes conjugate symmetry and thus only stores positive `m` 
        coefficients. Here we unpack that into harmonic coefficients of an 
        explicitly real signal.

    Warning:
        Note that the harmonic band-limit `L` differs to the HEALPix `lmax` convention,
        where `L = lmax + 1`.

    Note:
        Storage conventions for harmonic coefficients :math:`f_{(\ell,m)}`, for 
        e.g. :math:`L = 3`, are as follows.

        .. math::
            \text{ 2D data format}:
                \begin{bmatrix}
                    0 & 0 & flm_{(0,0)} & 0 & 0 \\
                    0 & flm_{(1,-1)} & flm_{(1,0)} & flm_{(1,1)} & 0 \\
                    flm_{(2,-2)} & flm_{(2,-1)} & flm_{(2,0)} & flm_{(2,1)} & flm_{(2,2)}
                \end{bmatrix}
        
        .. math::

            \text{HEALPix}: [flm_{(0,0)}, \dots, flm_{(2,0)}, flm_{(1,1)}, \dots, flm_{(L-1,1)}, \dots]

    Note:
        Returns harmonic coefficients of an explicitly real signal.

    Args:
        flm_hp (np.ndarray): HEALPix indexed harmonic coefficients.

        L (int): Harmonic band-limit.

    Returns:
        np.ndarray: 2D indexed harmonic coefficients.

    """
    flm_2d = np.zeros(flm_shape(L), dtype=np.complex128)

    if len(flm_hp.shape) != 1:
        raise ValueError("Healpix indexed flms are not flat")

    for el in range(L):
        flm_2d[el, L - 1 + 0] = flm_hp[hp_getidx(L, el, 0)]
        for m in range(1, el + 1):
            flm_2d[el, L - 1 + m] = flm_hp[hp_getidx(L, el, m)]
            flm_2d[el, L - 1 - m] = (-1) ** m * np.conj(flm_2d[el, L - 1 + m])

    return flm_2d


def flm_2d_to_hp(flm_2d: np.ndarray, L: int) -> np.ndarray:
    r"""
    Converts from 2D indexed harmonic coefficients to HEALPix (healpy) indexed
    coefficients.
    
    Note:
        HEALPix implicitly assumes conjugate symmetry and thus only stores positive `m` 
        coefficients. So this function discards the negative `m` values. This process 
        is NOT invertible! See the `healpy api docs <https://healpy.readthedocs.io/en/latest/generated/healpy.sphtfunc.alm2map.html>`_ 
        for details on healpy indexing and lengths.

    Note:
        Storage conventions for harmonic coefficients :math:`f_{(\ell,m)}`, for 
        e.g. :math:`L = 3`, are as follows.

        .. math::
            \text{ 2D data format}:
                \begin{bmatrix}
                    0 & 0 & flm_{(0,0)} & 0 & 0 \\
                    0 & flm_{(1,-1)} & flm_{(1,0)} & flm_{(1,1)} & 0 \\
                    flm_{(2,-2)} & flm_{(2,-1)} & flm_{(2,0)} & flm_{(2,1)} & flm_{(2,2)}
                \end{bmatrix}
        
        .. math::

            \text{HEALPix}: [flm_{(0,0)}, \dots, flm_{(2,0)}, flm_{(1,1)}, \dots, flm_{(L-1,1)}, \dots]

    Warning:
        Returns harmonic coefficients of an explicitly real signal.

    Warning:
        Note that the harmonic band-limit `L` differs to the HEALPix `lmax` convention,
        where `L = lmax + 1`.

    Args:
        flm_2d (np.ndarray): 2D indexed harmonic coefficients.

        L (int): Harmonic band-limit.
        
    Returns:
        np.ndarray: HEALPix indexed harmonic coefficients.
        
    """
    flm_hp = np.zeros(int(L * (L + 1) / 2), dtype=np.complex128)

    if len(flm_hp.shape) != 1:
        raise ValueError("HEALPix indexed flms are not flat")

    for el in range(L):
        for m in range(0, el + 1):
            flm_hp[hp_getidx(L, el, m)] = flm_2d[el, L - 1 + m]

    return flm_hp


def lm2lm_hp(flm: np.ndarray, L: int) -> np.ndarray:
    r"""
    Converts from 1D indexed harmonic coefficients to HEALPix (healpy) indexed
    coefficients.

    Note:
        HEALPix implicitly assumes conjugate symmetry and thus only stores positive `m`
        coefficients. So this function discards the negative `m` values. This process
        is NOT invertible! See the `healpy api docs <https://healpy.readthedocs.io/en/latest/generated/healpy.sphtfunc.alm2map.html>`_
        for details on healpy indexing and lengths.

    Note:
        Storage conventions for harmonic coefficients :math:`f_{(\ell,m)}`, for
        e.g. :math:`L = 3`, are as follows.

        .. math::

            \text{1D data format}:  [flm_{0,0}, flm_{1,-1}, flm_{1,0}, flm_{1,1}, \dots]

        .. math::

            \text{HEALPix}: [flm_{(0,0)}, \dots, flm_{(2,0)}, flm_{(1,1)}, \dots, flm_{(L-1,1)}, \dots]

    Warning:
        Returns harmonic coefficients of an explicitly real signal.

    Warning:
        Note that the harmonic band-limit `L` differs to the HEALPix :math`\ell_{\text{max}}`
        convention, where :math:`L = \ell_{\text{max}} + 1`.

    Args:
        flm (np.ndarray): 1D indexed harmonic coefficients.

        L (int): Harmonic band-limit.

    Returns:
        np.ndarray: HEALPix indexed harmonic coefficients.

    """
    flm_hp = np.zeros(int(L * (L + 1) / 2), dtype=np.complex128)

    for el in range(0, L):
        for m in range(0, el + 1):
            flm_hp[hp_getidx(L, el, m)] = flm[elm2ind(el, m)]

    return flm_hp
