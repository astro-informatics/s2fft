# s2fft CUDA plugins

CUDA extension of [s2fft](https://github.com/astro-informatics/s2fft), which runs the HEALPix ring FFTs of `method="jax_cuda"` as JAX FFI custom calls.
The sources in this directory build two packages: `s2fft-cuda12-plugin` with CUDA 12 and `s2fft-cuda13-plugin` with CUDA 13, following `jax-cuda12-plugin` and `jax-cuda13-plugin`.

For details of how to install these packages, please refer to [the "CUDA extension support" of the s2fft README](https://github.com/astro-informatics/s2fft#cuda-extension-support).
