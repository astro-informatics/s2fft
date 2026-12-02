from dataclasses import dataclass, replace
from functools import partial

import jax
import jax.numpy as jnp

from s2fft.sampling import reindex
from s2fft.utils import rotation


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["array"],
    meta_fields=["L", "spin", "reality", "layout"],
)
@dataclass(frozen=True, kw_only=True)
class Alm:
    r"""
    Spherical harmonic coefficients, the output of every ``forward_sht``.

    Layouts, from :mod:`s2fft.sampling.reindex`:

    * ``"2d"``: shape :math:`[L, 2L-1]`, indexed :math:`[\ell, L-1+m]`, with zeros for
      :math:`|m| > \ell`.
    * ``"1d"``: shape :math:`[L^2]`, index :math:`\ell^2 + \ell + m`.
    * ``"hp"``: healpy order, :math:`m \geq 0` only, for real signals.

    Args:
        array (jax.Array): Coefficients in the given layout.

        L (int): Harmonic band-limit.

        spin (int, optional): Harmonic spin. Defaults to 0.

        reality (bool, optional): Whether the signal on the sphere is real. Defaults to
            False.

        layout (str, optional): One of ``"2d"``, ``"1d"``, ``"hp"``. Defaults to
            ``"2d"``.

    """

    array: jax.Array
    L: int
    spin: int = 0
    reality: bool = False
    layout: str = "2d"

    def to_2d(self) -> "Alm":
        """Coefficients in the ``"2d"`` layout."""
        if self.layout == "1d":
            return replace(
                self, array=reindex.flm_1d_to_2d_fast(self.array, self.L), layout="2d"
            )
        if self.layout == "hp":
            return replace(
                self, array=reindex.flm_hp_to_2d_fast(self.array, self.L), layout="2d"
            )
        return self

    def to_1d(self) -> "Alm":
        """Coefficients in the ``"1d"`` layout."""
        return replace(
            self,
            array=reindex.flm_2d_to_1d_fast(self.to_2d().array, self.L),
            layout="1d",
        )

    def to_hp(self) -> "Alm":
        r"""
        Coefficients in the healpy layout, which keeps only :math:`m \geq 0` of a
        real signal.
        """
        return replace(
            self,
            array=reindex.flm_2d_to_hp_fast(self.to_2d().array, self.L),
            layout="hp",
        )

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
        :func:`s2fft.utils.rotation.rotate_flms` (the angles are static there). The
        result is in the ``"2d"`` layout.
        """
        alm_2d = self.to_2d()
        return replace(
            alm_2d,
            array=rotation.rotate_flms(alm_2d.array, self.L, (alpha, beta, gamma)),
        )
