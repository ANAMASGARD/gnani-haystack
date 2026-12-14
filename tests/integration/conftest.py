import os

import pytest


@pytest.fixture(autouse=True)
def require_live_tests():
    if os.getenv("GNANI_LIVE_TESTS") != "1":
        pytest.skip("Set GNANI_LIVE_TESTS=1 to spend Gnani API credits")
