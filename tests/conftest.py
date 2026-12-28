import pytest


@pytest.fixture(scope="session")
def gd():
    from jccgym.data import load_game_data

    return load_game_data()
