"""
Collection of shared fixtures.

To avoid having a single, long ``conftest.py`` file, ``S2FFT`` makes use of "local" pytest plugins
to provide fixtures that can be used across the entire test suite, but organised into (sub)directories
and smaller files.

The ``tests/fixtures`` directory (and subdirectories therein) are examined by ``pytest`` on test
discovery, by virtue of how the ``pytest_plugins`` variable is set below. This effectively causes
``pytest`` to read the content of all ``*.py`` files in the ``fixtures`` directory, and thus load
any fixtures or command-line options in them as if they had been defined inside this file. In turn,
this ensures any such fixtures are available for use within the entire test suite.
"""

from pathlib import Path

from .fixtures.caching.data_formats import get_test_data_format
from .fixtures.caching.directives import cache_directory, update_cache, use_cache
from .fixtures.caching.test_case_wrapper import cached_test_case_wrapper
from .fixtures.caching.test_cases import (
    cached_healpy_test_case,
    cached_so3_samples_test_case,
    cached_so3_test_case,
    cached_ssht_test_case,
)
from .fixtures.general import rng
from .fixtures.signal_generators import (
    flm_generator,
    flmn_generator,
    get_flm_and_precompute_kernel,
)

__all__ = [
    "get_test_data_format",
    "cache_directory",
    "update_cache",
    "use_cache",
    "cached_test_case_wrapper",
    "cached_healpy_test_case",
    "cached_so3_samples_test_case",
    "cached_so3_test_case",
    "cached_ssht_test_case",
    "rng",
    "flm_generator",
    "flmn_generator",
    "get_flm_and_precompute_kernel",
]

DEFAULT_SEED = 8966433580120847635


def pytest_addoption(parser):
    parser.addoption(
        "--seed",
        type=int,
        nargs="*",
        default=[DEFAULT_SEED],
        help=(
            "Seed(s) to use for random number generator fixture rng in tests. If "
            "multiple seeds are passed tests depending on rng will be run for all "
            "seeds specified."
        ),
    )
    parser.addoption(
        "--cache-directory",
        type=Path,
        default=Path(__file__).parent.parent / "cached-test-data",
        help="Path to access / store cached test data from / to.",
    )
    parser.addoption(
        "--use-cache",
        action="store_true",
        help="Use cached test data rather than generating dynamically.",
    )
    parser.addoption(
        "--update-cache",
        action="store_true",
        help="Update cached test data values.",
    )


def pytest_generate_tests(metafunc):
    option = "seed"
    if option in metafunc.fixturenames:
        metafunc.parametrize(option, metafunc.config.getoption(option))


def pytest_collection_modifyitems(items):
    for item in items:
        if "cached_test_case_wrapper" in getattr(item, "fixturenames", ()):
            item.add_marker("uses_cached_data")
