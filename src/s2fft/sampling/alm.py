from dataclasses import dataclass, replace
from enum import StrEnum
from functools import partial

import jax
import jax.numpy as jnp

from s2fft.sampling import reindex
from s2fft.utils import rotation


class AlmLayout(StrEnum):
    """
    Layout of the coefficients of an :class:`Alm`. The members are strings, so ``"2d"``
    and ``AlmLayout.TWO_D`` are the same argument.
    """

    TWO_D = "2d"
    ONE_D = "1d"
    HP = "hp"


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["array"],
    meta_fields=["L", "spin", "reality", "layout"],
)
@dataclass(frozen=True, kw_only=True)
class Alm:
    r"""
    Spherical harmonic coefficients with the parameters of their transform.

    Layouts of :class:`AlmLayout`, from :mod:`s2fft.sampling.reindex`, on the last axes
    of the array (any leading axes are batch axes):

    * ``TWO_D``: shape :math:`[\dots, L, 2L-1]`, indexed :math:`[\ell, L-1+m]`, with zeros
      for :math:`|m| > \ell`.
    * ``ONE_D``: shape :math:`[\dots, L^2]`, index :math:`\ell^2 + \ell + m`.
    * ``HP``: shape :math:`[\dots, L(L+1)/2]`, healpy order, :math:`m \geq 0` only, for
      real signals.

    Args:
        array: Coefficients in the given layout.
        L: Harmonic band-limit.
        spin: Harmonic spin.
        reality: Whether the signal on the sphere is real.
        layout: Member of :class:`AlmLayout`. Inferred from the last axes of ``array``
            when not given, then changed by the conversions.

    """

    array: jax.Array
    L: int
    spin: int = 0
    reality: bool = False
    layout: AlmLayout | None = None

    def __post_init__(self):
        """Infer the layout from the last axes of the array when it was not given."""
        if self.layout is None:
            shape = jnp.shape(self.array)
            if shape[-2:] == (self.L, 2 * self.L - 1):
                layout = AlmLayout.TWO_D
            elif shape[-1:] == (self.L**2,):
                layout = AlmLayout.ONE_D
            elif shape[-1:] == (self.L * (self.L + 1) // 2,):
                layout = AlmLayout.HP
            else:
                raise ValueError(
                    f"Array of shape {shape} matches no layout for L={self.L}: "
                    f"(..., {self.L}, {2 * self.L - 1}), (..., {self.L**2}) or "
                    f"(..., {self.L * (self.L + 1) // 2})."
                )
            object.__setattr__(self, "layout", layout)

    def to_2d(self) -> "Alm":
        """Coefficients in the ``TWO_D`` layout, unchanged when already in it."""
        if self.layout == AlmLayout.ONE_D:
            array = jnp.vectorize(
                reindex.flm_1d_to_2d_fast, excluded={1}, signature="(k)->(l,m)"
            )(self.array, self.L)
            return replace(self, array=array, layout=AlmLayout.TWO_D)
        if self.layout == AlmLayout.HP:
            array = jnp.vectorize(
                reindex.flm_hp_to_2d_fast, excluded={1}, signature="(k)->(l,m)"
            )(self.array, self.L)
            return replace(self, array=array, layout=AlmLayout.TWO_D)
        return self

    def to_1d(self) -> "Alm":
        """Coefficients in the ``ONE_D`` layout, unchanged when already in it."""
        if self.layout == AlmLayout.ONE_D:
            return self
        array = jnp.vectorize(
            reindex.flm_2d_to_1d_fast, excluded={1}, signature="(l,m)->(k)"
        )(self.to_2d().array, self.L)
        return replace(self, array=array, layout=AlmLayout.ONE_D)

    def to_hp(self) -> "Alm":
        r"""
        Coefficients in the healpy layout, which keeps only :math:`m \geq 0` of a
        real signal, unchanged when already in it.
        """
        if self.layout == AlmLayout.HP:
            return self
        array = jnp.vectorize(
            reindex.flm_2d_to_hp_fast, excluded={1}, signature="(l,m)->(k)"
        )(self.to_2d().array, self.L)
        return replace(self, array=array, layout=AlmLayout.HP)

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
        """Product of the array with ``x``, with NumPy broadcasting, in the same layout."""
        return replace(self, array=self.array * x)

    def rotate(self, alpha: float, beta: float, gamma: float) -> "Alm":
        r"""
        Rotation by the Euler angles :math:`(\alpha, \beta, \gamma)`, via
        :func:`s2fft.utils.rotation.rotate_flms` (the angles are static there), over
        any leading batch axes. The result is in the ``TWO_D`` layout.
        """
        alm_2d = self.to_2d()
        array = jnp.vectorize(
            rotation.rotate_flms, excluded={1, 2}, signature="(l,m)->(l,m)"
        )(alm_2d.array, self.L, (alpha, beta, gamma))
        return replace(alm_2d, array=array)
