import pytest

from src.predict import LeafDoctor


@pytest.fixture(scope="session")
def doctor():
    return LeafDoctor()
