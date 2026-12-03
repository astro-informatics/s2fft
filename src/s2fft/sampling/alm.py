from dataclasses import dataclass, replace
from functools import partial

import jax
import jax.numpy as jnp

from s2fft.sampling import reindex
from s2fft.utils import rotation

# Default of the layout field, meaning "infer it from the shape of the array". JAX
# rebuilds the pytree with the layout it stored, so __post_init__ infers it only when
# it sees this marker, at construction by the user.
LAYOUT_FROM_SHAPE = object()


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["array"],
    meta_fields=["L", "spin", "reality", "layout"],
)
@dataclass(frozen=True, kw_only=True)
class Alm:
    r"""
    Spherical harmonic coefficients, the output of every ``forward_sht``.

    Layouts, from :mod:`s2fft.sampling.reindex`, on the last axes of the array (any
    leading axes are batch axes):

    * ``"2d"``: shape :math:`[\dots, L, 2L-1]`, indexed :math:`[\ell, L-1+m]`, with zeros
      for :math:`|m| > \ell`.
    * ``"1d"``: shape :math:`[\dots, L^2]`, index :math:`\ell^2 + \ell + m`.
    * ``"hp"``: shape :math:`[\dots, L(L+1)/2]`, healpy order, :math:`m \geq 0` only, for
      real signals.

    Args:
        array (jax.Array): Coefficients in the given layout.

        L (int): Harmonic band-limit.

        spin (int, optional): Harmonic spin. Defaults to 0.

        reality (bool, optional): Whether the signal on the sphere is real. Defaults to
            False.

        layout (str, optional): One of ``"2d"``, ``"1d"``, ``"hp"``. Inferred from the
            last axes of ``array`` when not given, then changed by the conversions.

    """

    array: jax.Array
    L: int
    spin: int = 0
    reality: bool = False
    layout: str = LAYOUT_FROM_SHAPE

    def __post_init__(self):
        """Infer the layout from the last axes of the array when it was not given."""
        if self.layout is LAYOUT_FROM_SHAPE:
            shape = jnp.shape(self.array)
            if shape[-2:] == (self.L, 2 * self.L - 1):
                layout = "2d"
            elif shape[-1:] == (self.L**2,):
                layout = "1d"
            elif shape[-1:] == (self.L * (self.L + 1) // 2,):
                layout = "hp"
            else:
                raise ValueError(
                    f"Array of shape {shape} matches no layout for L={self.L}: "
                    f"(..., {self.L}, {2 * self.L - 1}), (..., {self.L**2}) or "
                    f"(..., {self.L * (self.L + 1) // 2})."
                )
            object.__setattr__(self, "layout", layout)

    def to_2d(self) -> "Alm":
        """Coefficients in the ``"2d"`` layout, unchanged when already in it."""
        if self.layout == "1d":
            array = jnp.vectorize(
                reindex.flm_1d_to_2d_fast, excluded={1}, signature="(k)->(l,m)"
            )(self.array, self.L)
            return replace(self, array=array, layout="2d")
        if self.layout == "hp":
            array = jnp.vectorize(
                reindex.flm_hp_to_2d_fast, excluded={1}, signature="(k)->(l,m)"
            )(self.array, self.L)
            return replace(self, array=array, layout="2d")
        return self

    def to_1d(self) -> "Alm":
        """Coefficients in the ``"1d"`` layout, unchanged when already in it."""
        if self.layout == "1d":
            return self
        array = jnp.vectorize(
            reindex.flm_2d_to_1d_fast, excluded={1}, signature="(l,m)->(k)"
        )(self.to_2d().array, self.L)
        return replace(self, array=array, layout="1d")

    def to_hp(self) -> "Alm":
        r"""
        Coefficients in the healpy layout, which keeps only :math:`m \geq 0` of a
        real signal, unchanged when already in it.
        """
        if self.layout == "hp":
            return self
        array = jnp.vectorize(
            reindex.flm_2d_to_hp_fast, excluded={1}, signature="(l,m)->(k)"
        )(self.to_2d().array, self.L)
        return replace(self, array=array, layout="hp")

    def cl(self, other: "Alm | None" = None) -> jnp.ndarray:
        r"""
        Angular power spectrum :math:`C_\ell = \sum_m a_{\ell m} b_{\ell m}^* / (2\ell+1)`,
        the auto-spectrum when ``other`` is None, the cross-spectrum otherwise.
        """
        a = self.to_2d().array
        b = a if other is None else other.to_2d().array
        nm = 2 * jnp.arange(self.L) + 1
        return (a * b.conj()).real.sum(-1) / nm

    def __add__(self, other: "Alm") -> "Alm":
        """Sum of two Alm with the same L, spin, reality and layout."""
        if (self.L, self.spin, self.reality, self.layout) != (
            other.L,
            other.spin,
            other.reality,
            other.layout,
        ):
            raise ValueError(
                "Alm addition needs the same L, spin, reality and layout, got "
                f"{(self.L, self.spin, self.reality, self.layout)} and "
                f"{(other.L, other.spin, other.reality, other.layout)}."
            )
        return replace(self, array=self.array + other.array)

    def __mul__(self, x) -> "Alm":
        r"""
        Product with a scalar, or with a :math:`b_\ell` of shape ``(L,)`` applied to
        the rows of the ``"2d"`` layout (the result is in that layout).
        """
        if jnp.ndim(x) == 0:
            return replace(self, array=self.array * x)
        alm_2d = self.to_2d()
        return replace(alm_2d, array=alm_2d.array * x[:, None])

    def rotate(self, alpha: float, beta: float, gamma: float) -> "Alm":
        r"""
        Rotation by the Euler angles :math:`(\alpha, \beta, \gamma)`, via
        :func:`s2fft.utils.rotation.rotate_flms` (the angles are static there), over
        any leading batch axes. The result is in the ``"2d"`` layout.
        """
        alm_2d = self.to_2d()
        array = jnp.vectorize(
            rotation.rotate_flms, excluded={1, 2}, signature="(l,m)->(l,m)"
        )(alm_2d.array, self.L, (alpha, beta, gamma))
        return replace(alm_2d, array=array)
