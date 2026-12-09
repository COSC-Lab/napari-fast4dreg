"""Shared pytest fixtures.

``record`` collects recovered-vs-true parameters from the round-trip tests.
If the environment variable ``FAST4DREG_SUMMARY`` names a file, all records
are written there as JSON at the end of the session (used by the VSC
validation jobs).
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

_RECORDS = []


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


@pytest.fixture
def record(request):
    def _record(**values):
        _RECORDS.append({"test": request.node.nodeid, **_jsonable(values)})

    return _record


def pytest_sessionfinish(session, exitstatus):
    path = os.environ.get("FAST4DREG_SUMMARY")
    if not path:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    try:
        from napari_fast4dreg import __version__
    except Exception:  # noqa: BLE001
        __version__ = "unknown"
    with open(path, "w") as fh:
        json.dump(
            {
                "package_version": __version__,
                "exitstatus": int(exitstatus),
                "records": _RECORDS,
            },
            fh,
            indent=2,
        )
