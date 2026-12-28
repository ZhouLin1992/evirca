import pytest

from evirca.runner import perceive_all
from evirca.synthetic import make_dataset


@pytest.fixture(scope="session")
def dataset():
    return make_dataset(n_incidents=6, seed=1)


@pytest.fixture(scope="session")
def evidence(dataset):
    return perceive_all(dataset)
