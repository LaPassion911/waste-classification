import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def cfg():
    from waste_cls.config import load_config

    return load_config()


@pytest.fixture(scope="session")
def root():
    return ROOT


def raw_data_present(cfg) -> bool:
    from waste_cls.config import resolve

    return resolve(cfg["data"]["image_root"]).exists()
