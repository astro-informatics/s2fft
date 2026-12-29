r"""
Gauss-Legendre nodes, as polar angles, and weights.

The nodes :math:`\theta_k` are the zeros of :math:`P_L(\cos\theta)`. Taking them as
:math:`\arccos` of the roots :math:`x_k` loses accuracy near the poles: there a rounding of
:math:`x_k` near :math:`\pm 1` moves :math:`\theta_k` by about :math:`u/\sin\theta_k`.
Here the nodes are found by Newton's method in :math:`\theta` instead, with :math:`P_L`
evaluated through the differences :math:`D_\ell = P_\ell - P_{\ell-1}` in
:math:`s = \sin^2(\theta/2)`, so that no rounded :math:`x = 1 - 2s` is formed. The
weights are :math:`2/(dP_L/d\theta)^2` at the final nodes, in float64.
"""

import operator
from functools import lru_cache

import numpy as np


def legendre_by_differences(s: np.ndarray, L: int):
    r"""
    :math:`P_L(1 - 2s)` and :math:`dP_L/d\theta`, in float64.

    With :math:`x = 1 - 2s` and :math:`D_\ell = P_\ell - P_{\ell-1}`, the three-term
    recurrence becomes :math:`(\ell + 1) D_{\ell+1} = \ell D_\ell - 2s(2\ell + 1) P_\ell`,
    in which :math:`s` enters only multiplicatively, so its relative accuracy is kept near
    the poles.
    """
    p, d = 1 - 2 * s, -2 * s
    for ell in range(1, L):
        d = (ell * d - 2 * s * (2 * ell + 1) * p) / (ell + 1)
        p = p + d
    # dP_L/dtheta = -sin(theta) P_L'(x), with x P_L - P_{L-1} = D_L - 2s P_L
    dpdt = L * (d - 2 * s * p) / (2 * np.sqrt(s * (1 - s)))
    return p, dpdt


@lru_cache(maxsize=16)
def compute_nodes_and_weights(L: int) -> tuple[np.ndarray, np.ndarray]:
    if L < 1:
        raise ValueError(f"Gauss-Legendre quadrature needs at least one node, not {L}.")
    k = np.arange(1, (L + 1) // 2 + 1)  # North, with the equator for odd L
    theta = np.pi * (4 * k - 1) / (4 * L + 2)
    for _ in range(50):
        p, dpdt = legendre_by_differences(np.sin(theta / 2) ** 2, L)
        step = p / dpdt
        theta = theta - step
        # Stop within a few ulps: rounding sets a floor there.
        if np.all(np.abs(step) <= 64 * np.spacing(theta)):
            break

    # The weights 2 / (dP_L/dtheta)^2 at the final angles
    s = np.sin(theta / 2) ** 2
    _, dpdt = legendre_by_differences(s, L)
    weights = 2 / dpdt**2

    thetas = np.concatenate([theta, np.pi - theta[: L // 2][::-1]])
    weights = np.concatenate([weights, weights[: L // 2][::-1]])
    return thetas, weights


def nodes_and_weights(L: int) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Gauss-Legendre nodes as polar angles, in ascending order, and their weights.

    Args:
        L (int): Number of nodes, the harmonic band-limit for GL sampling.

    Returns:
        Tuple[np.ndarray, np.ndarray]: The angles :math:`\theta_k`, the zeros of
        :math:`P_L(\cos\theta)`, and the weights :math:`w_k` of the quadrature on
        :math:`x = \cos\theta \in [-1, 1]`, in float64.

    """
    thetas, weights = compute_nodes_and_weights(operator.index(L))
    return thetas.copy(), weights.copy()
