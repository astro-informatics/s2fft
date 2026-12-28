"""Deprecation warnings for arguments and functions that s2fft no longer uses."""

import warnings


def warn_precomps_deprecated(function: str | None = None, stacklevel: int = 2) -> None:
    """
    Warn that precomputed Wigner-d recursion coefficients are deprecated.

    The recursions evaluate their starting values and coefficients on the fly, so
    s2fft no longer uses precomputed ones: the ``precomps`` arguments of the transforms
    are ignored, and the functions that generate them are kept only for backward
    compatibility. Both will be removed in version 2.2.

    Args:
        function (str, optional): Name of the deprecated function that generates the
            coefficients, or None for a ``precomps`` argument. Defaults to None.

        stacklevel (int, optional): As for :func:`warnings.warn`, counted from the
            caller of this function: the default 2 points the warning at the code that
            called it. Defaults to 2.

    """
    subject = (
        "The precomps argument is deprecated and ignored"
        if function is None
        else f"{function} is deprecated, since s2fft no longer uses its output"
    )
    warnings.warn(
        f"{subject}: the Wigner-d recursions evaluate their starting values and "
        "coefficients on the fly. It will be removed in version 2.2.",
        DeprecationWarning,
        stacklevel=stacklevel + 1,
    )


def warn_spmd_deprecated(stacklevel: int = 2) -> None:
    """
    Warn that the ``spmd`` argument of the JAX transforms is deprecated.

    It mapped the latitudinal recursion over the available devices with ``jax.pmap``,
    which JAX has deprecated. The transforms now run on one device, and ``spmd`` will
    be removed in version 2.2.

    Args:
        stacklevel (int, optional): As for :func:`warnings.warn`, counted from the
            caller of this function: the default 2 points the warning at the code that
            called it. Defaults to 2.

    """
    warnings.warn(
        "The spmd argument is deprecated and ignored: the transforms run on one device. "
        "It will be removed in version 2.2.",
        DeprecationWarning,
        stacklevel=stacklevel + 1,
    )


def warn_nside_deprecated() -> None:
    """
    Warn that the ``nside`` argument of the latitudinal steps is deprecated.

    The steps do not use ``nside``, since the colatitudes give the rings. It will be
    removed in version 2.2. The warning points at the code that called the step.
    """
    warnings.warn(
        "The nside argument is deprecated and ignored: the colatitudes give the rings. "
        "It will be removed in version 2.2.",
        DeprecationWarning,
        stacklevel=3,
    )


def warn_string_api_deprecated(function: str) -> None:
    """
    Warn that a transform that takes the name of a sampling scheme is deprecated.

    The transforms of :mod:`s2fft.transforms.sht` take a sampling object instead. The
    old ones are kept only for backward compatibility, and will be removed in version
    2.2. The warning points at the code that called the transform.

    Args:
        function: Name of the deprecated transform, ``"forward"`` or ``"inverse"``.

    """
    warnings.warn(
        f"s2fft.{function} is deprecated: use s2fft.sht.{function} with a sampling "
        "object, such as s2fft.MWSampling. It will be removed in version 2.2.",
        DeprecationWarning,
        stacklevel=3,
    )
