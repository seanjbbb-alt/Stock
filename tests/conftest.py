import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quantsignal.config import Settings  # noqa: E402
from quantsignal.data.prices import synthetic_ohlcv  # noqa: E402


@pytest.fixture
def settings(tmp_path):
    return Settings(data_source="synthetic", cache_dir=tmp_path, n_splits=4, min_train_days=400)


@pytest.fixture(scope="session")
def prices():
    return synthetic_ohlcv("TEST", n=1600, end="2024-12-31")


@pytest.fixture(scope="session")
def bench():
    return synthetic_ohlcv("SPY", n=1600, end="2024-12-31")
