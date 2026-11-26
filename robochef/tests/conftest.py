import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from robochef.environments.base_env import KitchenBaseEnv  # noqa: E402


@pytest.fixture(scope="module")
def env():
    e = KitchenBaseEnv(max_episode_steps=10**6)
    yield e
    e.close()
