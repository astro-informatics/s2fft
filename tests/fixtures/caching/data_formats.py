import json
from collections.abc import Callable, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, NamedTuple, ParamSpec, TypeAlias

import numpy as np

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


TEST_DATA_FORMATS = MappingProxyType(
    {
        "npz": _TestDataFormat("npz", _npz_load, _npz_save),
        "json": _TestDataFormat("json", _json_load, _json_save),
    }
)
