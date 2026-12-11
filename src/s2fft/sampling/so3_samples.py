import numpy as np

from s2fft.sampling import s2_samples as samples


def f_shape(
    L: int,
    N: int,
    sampling: str = "mw",
    nside: int | None = None,
    n_gauss: int | None = None,
) -> tuple[int, int, int]:
    r"""
    Computes the pixel-space sampling shape for signal on the rotation group
    :math:`SO(3)`.

    Note:
        Importantly, the convention adopted for storage of :math:`f` is :math:`[\gamma,
        \beta, \alpha]`, for Euler angles :math:`(\alpha, \beta, \gamma)` following the
        :math:`zyz` Euler convention, in order to simplify indexing for internal use.
        For a given :math:`\gamma` we thus recover a signal on the sphere indexed by
        :math:`[\theta, \phi]`, i.e. we associate :math:`\beta` with :math:`\theta` and
        :math:`\alpha` with :math:`\phi`.

    Args:
        L: Harmonic band-limit.
        N: Directional band-limit.
        sampling: Sampling scheme. Supported sampling schemes include
            {"mw", "mwss", "dh", "gl", "healpix", "octahedral", "reduced_gaussian"}.
        nside: HEALPix Nside resolution parameter. Only required
            if sampling="healpix".
        n_gauss: Gaussian grid number, the number of :math:`\beta`
            rings between a pole and the equator. Only required if
            sampling="octahedral" or "reduced_gaussian".

    Raises:
        ValueError: Unknown sampling scheme.

    Returns:
        Shape of pixel-space sampling of rotation group :math:`SO(3)`.

    """
    if sampling in ["mw", "mwss", "dh", "gl"]:
        return _ngamma(N), _nbeta(L, sampling), _nalpha(L, sampling)

    elif sampling.lower() == "healpix":
        return _ngamma(N), 12 * nside**2

    elif samples.is_reduced_gaussian(sampling):
        return _ngamma(N), *samples.f_shape(L, sampling, nside, n_gauss)

    else:
        raise ValueError(f"Sampling scheme sampling={sampling} not supported")


def flmn_shape(L: int, N: int) -> tuple[int, int, int]:
    r"""
    Computes the shape of Wigner coefficients for signal on the rotation group
    :math:`SO(3)`.

    Args:
        L: Harmonic band-limit.
        N: Directional band-limit.

    Returns:
        Shape of Wigner space sampling of rotation group :math:`SO(3)`.

    """
    return 2 * N - 1, L, 2 * L - 1


def fnab_shape(
    L: int, N: int, sampling: str = "mw", nside: int | None = None
) -> tuple[int, int, int]:
    r"""
    Computes the shape of Wigner coefficients for signal on the rotation group
    :math:`SO(3)`.

    Args:
        L: Harmonic band-limit.
        N: Directional band-limit.
        sampling: Sampling scheme. Supported sampling schemes include
            {"mw", "mwss", "dh", "gl"}.
        nside: HEALPix Nside resolution parameter.

    Raises:
        ValueError: Unknown sampling scheme.

    Returns:
        Shape of Wigner space sampling of rotation group :math:`SO(3)`.

    """
    return _ngamma(N), *samples.ftm_shape(L, sampling, nside)


def flmn_shape_1d(L: int, N: int) -> int:
    r"""
    Computes the number of non-zero Wigner coefficients.

    Args:
        L: Harmonic band-limit.
        N: Directional band-limit.

    Returns:
        Total number of non-zero Wigner coefficients.

    """
    return (2 * N - 1) * L * L


def _nalpha(L: int, sampling: str = "mw") -> int:
    r"""
    Computes the number of :math:`\alpha` samples.

    Args:
        L: Harmonic band-limit.
        sampling: Sampling scheme. Supported sampling schemes include
            {"mw", "mwss", "dh", "gl"}.

    Raises:
        ValueError: Unknown sampling scheme.

    Returns:
        Number of :math:`\alpha` samples.

    """
    if sampling.lower() in ["mw", "dh", "gl"]:
        return 2 * L - 1

    elif sampling.lower() == "mwss":
        return 2 * L

    else:
        raise ValueError(f"Sampling scheme sampling={sampling} not supported")


def _nbeta(L: int, sampling: str = "mw") -> int:
    r"""
    Computes the number of :math:`\beta` samples.

    Args:
        L: Harmonic band-limit.
        sampling: Sampling scheme. Supported sampling schemes include
            {"mw", "mwss", "dh", "gl"}.

    Raises:
        ValueError: Unknown sampling scheme.

    Returns:
        Number of :math:`\beta` samples.

    """
    if sampling.lower() in ["mw", "gl"]:
        return L

    elif sampling.lower() == "mwss":
        return L + 1

    elif sampling.lower() == "dh":
        return 2 * L

    else:
        raise ValueError(f"Sampling scheme sampling={sampling} not supported")


def _ngamma(N: int) -> int:
    r"""
    Computes the number of :math:`\gamma` samples.

    Args:
        N: Directional band-limit.

    Returns:
        Number of :math:`\gamma` samples, by default :math:`2N-1`.

    """
    return 2 * N - 1


def elmn2ind(el: int, m: int, n: int, L: int, N: int) -> int:
    r"""
    Convert from Wigner space 3D indexing of :math:`(\ell,m, n)` to 1D index.

    Args:
        el: Harmonic degree :math:`\ell`.
        m: Harmonic order :math:`m`.
        n: Directional order :math:`n`.
        L: Harmonic band-limit.
        N: Directional band-limit.

    Returns:
        Corresponding 1D index in Wigner space.

    """
    n_offset = (N - 1 + n) * L * L
    el_offset = el * el
    return n_offset + el_offset + el + m


def flmn_3d_to_1d(flmn_3d: np.ndarray, L: int, N: int) -> np.ndarray:
    r"""
    Convert from 3D indexed Wigner coefficients to 1D indexed coefficients.

    Args:
        flm_3d: 3D indexed Wigner coefficients, index order
            :math:`[\ell, m, n]`.
        L: Harmonic band-limit.
        N: Directional band-limit.

    Raises:
        ValueError: `flmn` is already 1D indexed.

        ValueError: `flmn` is not 3D.

    Returns:
        1D indexed Wigner coefficients, C flatten index priority :math:`n, \ell, m`.

    """
    flmn_1d = np.zeros(flmn_shape_1d(L, N), dtype=np.complex128)

    if len(flmn_3d.shape) == 1:
        raise ValueError("flmn is already 1D indexed")
    elif len(flmn_3d.shape) != 3:
        raise ValueError(
            f"Cannot convert flmn of dimension {flmn_3d.shape} to 1D indexing"
        )

    for n in range(-N + 1, N):
        for el in range(L):
            for m in range(-el, el + 1):
                flmn_1d[elmn2ind(el, m, n, L, N)] = flmn_3d[N - 1 + n, el, L - 1 + m]

    return flmn_1d


def flmn_1d_to_3d(flmn_1d: np.ndarray, L: int, N: int) -> np.ndarray:
    r"""
    Convert from 1D indexed Wigner coefficients to 3D indexed coefficients.

    Args:
        flm_1d : 1D indexed Wigner coefficients, C flatten index priority :math:`n, \ell, m`.
        L: Harmonic band-limit.
        N: Directional band-limit.

    Raises:
        ValueError: `flmn` is already 3D indexed.
        ValueError: `flmn` is not 1D.

    Returns:
        3D indexed Wigner coefficients, index order :math:`[\ell, m, n]`.

    """
    flmn_3d = np.zeros(flmn_shape(L, N), dtype=np.complex128)

    if len(flmn_1d.shape) == 3:
        raise ValueError("Flmn is already 3D indexed")
    elif len(flmn_1d.shape) != 1:
        raise ValueError(
            f"Cannot convert flmn of dimension {flmn_1d.shape} to 3D indexing"
        )

    for n in range(-N + 1, N):
        for el in range(L):
            for m in range(-el, el + 1):
                flmn_3d[N - 1 + n, el, L - 1 + m] = flmn_1d[elmn2ind(el, m, n, L, N)]

    return flmn_3d
