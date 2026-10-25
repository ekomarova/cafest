from __future__ import annotations

import pytest
import sanity_common


def pytest_collection_modifyitems(items):
    for item in items:
        if "tests/sanity/" in str(item.fspath).replace("\\", "/"):
            item.add_marker(pytest.mark.sanity)


@pytest.fixture(scope="session", autouse=True)
def _write_results():
    yield
    sanity_common.write_results()
