import json
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, NamedTuple, ParamSpec, TypeAlias

import numpy as np
import pytest

P = ParamSpec("P")
TestData: TypeAlias = Mapping[str, Any]


class _TestDataFormat(NamedTuple):
    extension: str
    load: Callable[[Path], TestData]
    save: Callable[[Path, TestData], None]


def _npz_load(path: Path) -> TestData:
    return np.load(path)


def _npz_save(path: Path, data: TestData) -> None:
    return np.savez_compressed(path, **data)


def _json_load(path: Path) -> TestData:
    with path.open("r") as f:
        return json.load(f)


def _json_save(path: Path, data: TestData) -> None:
    with path.open("w") as f:
        json.dump(data, f)


@pytest.fixture(scope="session")
def get_test_data_format() -> dict[str, _TestDataFormat]:
    """
    Function to get object defining format-specific methods to use when reading/writing data.

    Exposure as a constant (session-scoped) fixture allows use across the entire testing suite,
    without re-generation for each test.
    """

    def get_format(format: str) -> _TestDataFormat:
        return {
            "npz": _TestDataFormat("npz", _npz_load, _npz_save),
            "json": _TestDataFormat("json", _json_load, _json_save),
        }[format]

    return get_format
