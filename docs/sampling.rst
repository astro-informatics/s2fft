Sampling schemes
================

.. image:: https://raw.githubusercontent.com/astro-informatics/s2fft/main/docs/assets/figures/spherical_sampling.png
    :width: 700
    :alt: Visualization of spherical sampling schemes
    :align: center
    :class: dark-light

The structure of the algorithms implemented in ``S2FFT`` can support a number of sampling schemes, which we give a brief overview of here.
An at-a-glance summary of the differences between the supported sampling schemes is also provided :ref:`in the table below <sampling-comparison-table>`, with further information available in the dedicated section for each scheme.
A more thorough overview of most of the schemes can be found in section 4.2 of `Price & McEwen (2025) <https://arxiv.org/abs/2311.14670>`_.

We adopt the usual ``S2FFT`` conventions for spherical coordinates; :math:`\theta\in[0, \pi]` (colatitude) and :math:`\varphi\in[0,2\pi)` (longitude), with :math:`\theta_t` and :math:`\varphi_p` being the discretised samples (indexed by :math:`t` and :math:`p`) drawn by the sampling scheme.
We denote by :math:`L` the band-limit of the signals we are considering.

.. _sampling-comparison-table:

.. list-table:: At-a-glance comparison of sampling schemes
    :header-rows: 1
    :align: center
    :width: 95
    :widths: 20 10 30 15 15 15

    * - Scheme
      - API string
      - Number of sample points [#n-samples-vs-memory-storage]_
      - Equi-angular
      - Equal region area
      - Sampling theorem
    * - :ref:`mcewen-wiaux-mw`
      - ``"mw"``
      - :math:`L\times(2L-1)`
      - Yes
      - No
      - Yes
    * - :ref:`mcewen-wiaux-mwss`
      - ``"mwss"``
      - :math:`(L+1)\times 2L`
      - Yes
      - No
      - Yes
    * - :ref:`driscoll-healy-dh`
      - ``"dh"``
      - :math:`2L\times (2L-1)`
      - Yes
      - No
      - Yes
    * - :ref:`gauss-legendre-gl`
      - ``"gl"``
      - :math:`L\times (2L-1)`
      - No
      - No
      - Yes
    * - :ref:`healpix`
      - ``"healpix"``
      - :math:`12 N_{side}^2`
      - No
      - Yes
      - No
    * - :ref:`clenshaw-curtis-cc`
      - ``"cc"``
      - :math:`(2L - 1) \times 2L`
      - Yes
      - No
      - Yes
    * - :ref:`fejer-rule-2-f2`
      - ``"f2"``
      - :math:`(2L - 1) \times 2L`
      - Yes
      - No
      - Yes
    * - :ref:`octahedral`
      - ``"octahedral"``
      - :math:`4N(N+9)`
      - No
      - No
      - No
    * - :ref:`reduced-gaussian`
      - ``"reduced_gaussian"``
      - Tabulated, 542,080 for N320
      - No
      - No
      - No

Specifying sampling schemes in ``S2FFT``
----------------------------------------

All transforms implemented by ``S2FFT`` must be informed of which sampling scheme has been used to draw signal values on the sphere (with the default typically being the :ref:`MW <mcewen-wiaux-mw>` scheme).
This is specified by providing the ``sampling`` argument to the transform in question, when the transform is called.
Other utility functions also accept a ``sampling`` argument, which is used to adjust the behaviour of the function accordingly based on the sampling scheme being used.

.. FIXME might work better as a full-on notebook example?

As a (somewhat trivial) example to illustrate these conventions, we will generate the :math:`\theta_t, \varphi_p` sample grids for the MW and GL schemes.
Then, we will sample a known signal at these grid points, and have ``S2FFT`` perform forward transforms on the resulting samples in accordance with the sampling schemes.
We will then confirm that the harmonic coefficients computed from each set of sample data are close, to within computational error.
First, we must perform some setup:

.. code-block:: python

  import jax
  jax.config.update("jax_enable_x64", True)

  import jax.numpy as jnp

  from s2fft.transforms.spherical import forward, inverse
  from s2fft.sampling.s2_samples import thetas, phis_equiang

  L = 512

  def signal(theta, phi):
      """Our known signal function, that we will 'sample' from."""
      return jnp.sin(theta)**2 * jnp.sin(phi)

We can generate arrays containing the :math:`\theta_t` and :math:`\varphi_p` sample coordinates for the MW and GL schemes using :func:`~s2fft.sampling.s2_samples.thetas` and :func:`~s2fft.sampling.s2_samples.phis_equiang`.
Passing the ``sampling`` argument to each of these functions specifies which scheme we want to generate sample coordinates for.
We then evaluate our known signal function at the sample points to generate our 'samples' / 'observations' for each scheme.

.. code-block:: python

  # Generate (theta, phi) points used by the MW scheme
  mw_thetas, mw_phis = thetas(L, sampling="mw"), phis_equiang(L, sampling="mw")
  # Generate (theta, phi) points used by the GL scheme
  gl_thetas, gl_phis = thetas(L, sampling="gl"), phis_equiang(L, sampling="gl")

  # We now pretend we have two different observations of this signal,
  # but which sampled it using different schemes.
  mw_signal_samples = signal(*jnp.meshgrid(mw_thetas, mw_phis, indexing='ij'))
  gl_signal_samples = signal(*jnp.meshgrid(gl_thetas, gl_phis, indexing='ij'))

Now that we have two sets of samples from the same signal, we can forward transform obtain the harmonic coefficients.
In each case, we need to specify which sampling scheme was used to obtain the data, by passing the ``sampling`` argument to the :func:`~s2fft.transforms.spherical.forward` transform when we call it.
Our signal is not band-limited, but using by using a suitably high band-limit we expect the computed harmonic coefficients for both transforms to be close.

.. code-block:: python

  # Forward-transform the same signal, but sampled using different schemes
  flm_mw = forward(mw_signal_samples, L, sampling="mw", method="jax")
  flm_gl = forward(gl_signal_samples, L, sampling="gl", method="jax")
  
  # The norm of the greatest different between harmonic coefficients
  # is approximately 2e-8 with L = 512.
  jnp.assert_allclose(flm_mw, flm_gl)
  print(f"max| flm_mw - flm_gl | = {jnp.max(jnp.abs(flm_mw - flm_gl)):.5e}")
  # Output: max| flm_mw - flm_gl | = 2.03065e-08

Sampling schemes
================

.. _mcewen-wiaux-mw:

McEwen & Wiaux (MW)
-------------------

The MW sampling theorem reduces the Nyquist rate on the sphere by a factor of two compared to the :ref:`DH scheme <driscoll-healy-dh>`, halving the number of spherical samples required.

It also requires fewer sampling points than the :ref:`GL scheme <gauss-legendre-gl>`, though asymptotically the number of sampling points used by GL is the same as MW.

Sample positions are defined by

.. math::

  \theta_t  &= \frac{\pi (2t+1)}{2L-1}, &\quad t\in\lbrace 0,1,...,L-1 \rbrace, \\
  \varphi_p &= \frac{2\pi p}{2L-1},     &\quad p\in\lbrace 0,1,...,2L-2\rbrace.

The scheme uses an array of size :math:`L \times (2L-1)` to store the signal.
However, total number of distinct sites on the sphere used by this sampling scheme is :math:`N_{MW} = (L-1)(2L-1)+1 \sim 2L^2`.

Further information; `McEwen & Wiaux (2012) <https://arxiv.org/abs/1110.6298>`_.

.. _mcewen-wiaux-mwss:

McEwen & Wiaux Symmetric Sampling (MWSS)
----------------------------------------

This sampling scheme uses slightly more samples than MW, requiring an array holding :math:`(L+1)\times 2L` elements (with :math:`2(L^2 - L + 1)` independent degrees of freedom).
Asymptotically, we still only require :math:`\sim 2L^2` elements in memory as :math:`L` increases.
In exchange for slightly higher memory usage, the sample locations possess antipodal symmetry.

Sample positions are defined by

.. math::

  \theta_t  &= \frac{2\pi t}{2L},  &\quad t\in\lbrace 0,1,...,L   \rbrace, \\
  \varphi_p &= \frac{2\pi p}{2L},  &\quad p\in\lbrace 0,1,...,2L-1\rbrace.

Further information; `Ocampo, Price, & McEwen (2023) <https://arxiv.org/abs/2209.13603>`_.

.. _driscoll-healy-dh:

Driscoll & Healy (DH)
---------------------

Sample positions are defined by

.. math::

  \theta_t  &= \frac{\pi (2t+1)}{4L},  &\quad t\in\lbrace 0, 1, ..., 2L-1\rbrace, \\
  \varphi_p &= \frac{2\pi p}{2L-1},    &\quad p\in\lbrace 0, 1, ..., 2L-2\rbrace.

This requires :math:`2L \times (2L-1) \sim 4L^2` elements to be held in memory, and since the poles are not sample points, the same number of independent degrees of freedom to represent the signal.

Further information; `Driscoll & Healy (1995) <https://www.sciencedirect.com/science/article/pii/S0196885884710086>`_, (however it should be noted that ``S2FFT`` adopts the :math:`\theta` positions given in `Healy et al. (2003) <https://link.springer.com/article/10.1007/s00041-003-0018-9>`_ and a slightly more efficient :math:`\varphi` sampling scheme).

.. _gauss-legendre-gl:

Gauss-Legendre (GL)
-------------------

The GL sampling theorem also requires an array of :math:`L\times (2L-1) \sim 2L^2` elements to represent the signal.
Like :ref:`DH <driscoll-healy-dh>`, there is no redundancy in samples at the poles, so the same number of independent degrees of freedom are needed.

The :math:`\theta_t` are determined by the roots of the Legendre polynomials of order :math:`L`, whilst the :math:`\varphi_p` are defined by

.. math::

  \varphi_p = \frac{2\pi p}{2L-1},  \quad p\in\lbrace 0, 1, ...,2L-2\rbrace.

Further information; `Gauss-Legendre (1986) <https://link.springer.com/article/10.1007/BF02519350>`_.

.. _healpix:

HEALPix
-------

HEALPix sampling provides regions (pixels) of equal areas which can have many practical advantages.
Unlike the other schemes, the sample points do not get denser as one approaches the poles, for example.

However, HEALPix sampling **does not** exhibit a sampling theorem and so round-tripping through the corresponding harmonic transforms **does not** recover the original signal or coefficients to machine precision but instead exhibits some non-negligible error.
An `iterative refinement <https://en.wikipedia.org/wiki/Iterative_refinement>`_ scheme can be applied to the forward transform to reduce this round-trip error at the cost of additional computation.
This can be applied in ``S2FFT``'s forward transforms by setting the `iter` argument to the number of iterations to perform, with more iterations giving a smaller round-trip error.

A HEALPix grid is defined by a resolution parameter :math:`N_{side}`, requiring :math:`12 N_{side}^2` elements (and independent degrees of freedom) stored in memory.
Given a resolution parameter, the grid will contain :math:`N_{hp} = 12 N_{side}^2` regions of the same area :math:`\frac{\pi}{3N_{side}^2}`.
The regions will be laid out on :math:`4N_{side}-1` iso-latitude rings, and the distribution of regions will be symmetric about the equator.
For the equations defining the exact positioning of the regions, their centres, their boundaries, and how they are organised into an array, see section 5 of `Gorski et al. (2005) <https://arxiv.org/abs/astro-ph/0409513>`_.

Further information; `Gorski et al. (2005) <https://arxiv.org/abs/astro-ph/0409513>`_.

.. _clenshaw-curtis-cc:

Clenshaw-Curtis (CC)
--------------------

Clenshaw-Curtis quadrature `(Cleshaw and Curtis, 1960) <https://doi.org/10.1007/BF01386223>`_,
is based on expansion of the integrand in terms of Chebyshev polynomials.
It can be used in a spherical harmonic transform setting to numerically compute integrals over the co-latitude,
:math:`\theta`, dimension. 
Clenshaw-Curtis quadrature requires roughly double the number of nodes to exactly integrate a polynomial of a given degree
compared to Gauss-Legendre quadrature,
however the co-latitude nodes are equispaced and grids of different resolutions can be nested.

Sample positions are defined by

.. math::

  \theta_t  &= \frac{\pi t}{2L-2},  &\quad t\in\lbrace 0,1,...,2L-2   \rbrace, \\
  \varphi_p &= \frac{2\pi p}{2L},    &\quad p\in\lbrace 0,1,...,2L-1\rbrace.

Note that here we follow the original definition of the Clenshaw-Curtis quadrature rule
and include samples at both poles, and as there are :math:`2L-1` :math:`\theta` samples,
we require that :math:`L \geq 2`.
An analogous scheme which excludes the pole is available as :ref:`F2 <fejer-rule-2-f2>`.
Due to the redundancy in samples at the poles,
the total number of distinct sites on the sphere used by this sampling scheme is :math:`(2L-3)(2L)+2 = 4L^2 -6L + 2`.

For further information see `Hotte and Ujiie (2018) <https://doi.org/10.1002%2Fqj.3282>`_.

.. _fejer-rule-2-f2:

Fejér's second rule (F2)
------------------------

Fejér quadrature `(Fejer, 1933) <http://projecteuclid.org/euclid.bams/1183496842>`_,
is closely related to Clenshaw-Curtis quadrature.
Fejér's second rule can be used to define a sampling scheme analagous to :ref:`CC <clenshaw-curtis-cc>` but with the poles excluded.

Sample positions are defined by

.. math::

  \theta_t  &= \frac{\pi(t + 1)}{2L},  &\quad t\in\lbrace 0,1,...,2L-2   \rbrace, \\
  \varphi_p &= \frac{2\pi p}{2L},    &\quad p\in\lbrace 0,1,...,2L-1\rbrace.

This requires :math:`(2L-1) \times 2L = 4L^2 - 2L` elements to be held in memory,
and since the poles are not sample points,
the same number of independent degrees of freedom to represent the signal.

For further information see `Hotte and Ujiie (2018) <https://doi.org/10.1002%2Fqj.3282>`_.

.. _octahedral:

Octahedral reduced Gaussian (O\ :math:`N`)
------------------------------------------

The octahedral grid O\ :math:`N` of ECMWF has :math:`2N` rings at the Gauss-Legendre colatitudes, where :math:`N` (``n_gauss``) is the number of rings between a pole and the equator.
Ring :math:`i = 1, \dots, N`, counted from the nearest pole, holds :math:`4i + 16` equally spaced samples, from 20 next to the pole to :math:`4N + 16` at the equator, so the grid has :math:`4N(N+9)` samples in total.
Malardel et al. (2016) designed the grid by mapping each hemisphere onto four faces of an octahedron, with one more sample per face on each ring towards the equator.

Sample positions are defined by

.. math::

  \theta_t &= \arccos \mu_t, &\quad t\in\lbrace 0,1,...,2N-1 \rbrace, \\
  \varphi_{t,p} &= \frac{2\pi p}{n_{\varphi,t}}, &\quad p\in\lbrace 0,1,...,n_{\varphi,t}-1 \rbrace,

where the :math:`\mu_t` are the roots of the Legendre polynomial of order :math:`2N` and :math:`n_{\varphi,t}` is the number of samples on ring :math:`t`, given by :func:`~s2fft.sampling.s2_samples.nphi_reduced_gaussian`.
The signal is stored as a one-dimensional array of the rings, from north to south.

On ring :math:`t` the transforms keep the orders :math:`|m| \leq m_{\max,t}` of :func:`~s2fft.sampling.s2_samples.m_max_reduced_gaussian`, the linear, quadratic or cubic cut-off of ECMWF's ectrans.
The transforms are exact when every ring keeps the orders up to :math:`L-1` and :math:`2N \geq L`.
The polar rings hold 20 samples, so this condition requires :math:`L \leq 9` from O9, and :math:`L \leq 10` on the smaller grids.
ECMWF pairs the grid O1280 with the cubic truncation TCo1279, that is :math:`L = N`.

For further information see `Malardel et al. (2016) <https://doi.org/10.21957/zwdu9u5i>`_.

.. _reduced-gaussian:

Classic reduced Gaussian (N\ :math:`N`)
---------------------------------------

The classic reduced Gaussian grids of ECMWF, N16 to N1280, have the same :math:`2N` Gauss-Legendre rings as the :ref:`octahedral grid <octahedral>`.
ECMWF reduces the number of samples on each ring towards the poles to keep the distance between neighbouring samples approximately constant (Hortal & Simmons, 1991).
``S2FFT`` takes the ring lengths of the 19 grids from ECMWF's Atlas library, in ``s2fft/sampling/reduced_gaussian_tables.py``: products of 2, 3 and 5, from 18 or 20 samples next to the pole to :math:`4N` at the equator.
Each grid is the linear grid of the truncation :math:`T = 2N - 1`, from TL31 for N16 to TL2559 for N1280, and N320 holds 542,080 samples.
The sample positions follow the equations of the :ref:`octahedral grid <octahedral>` with these ring lengths, and the transforms keep the same cut-off.
The exactness condition requires :math:`L \leq 8` on N80 to N1280, whose polar rings hold 18 samples, and :math:`L \leq 9` on N16 to N64.

For further information see `Hortal & Simmons (1991) <https://doi.org/10.1175/1520-0493(1991)119%3C1057:UORGGI%3E2.0.CO;2>`_ and `Malardel et al. (2016) <https://doi.org/10.21957/zwdu9u5i>`_.

.. rubric:: Footnotes

.. [#n-samples-vs-memory-storage] The "number of sample points" listed here refers to the size of the array recording sample values in memory.
  This is distinct from the "number of independent degrees of freedom" (the "number of sites on the sphere that we are required to sample") to represent a signal, since many sampling schemes have overlapping sample points at the north (:math:`\theta=0`) and south (:math:`\theta=\pi`) poles.
  Both values are quoted in the corresponding section for each scheme, but :ref:`the table <sampling-comparison-table>` only lists the former (size of the array representing a signal).