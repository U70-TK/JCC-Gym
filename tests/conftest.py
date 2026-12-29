import os

import pytest

os.environ["WANDB_MODE"] = "disabled"  # no test opens a wandb run


@pytest.fixture(scope="session")
def gd():
    from jccgym.data import load_game_data

    return load_game_data()
