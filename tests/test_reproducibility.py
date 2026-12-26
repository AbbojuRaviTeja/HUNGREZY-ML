import random

import numpy as np
import pytest

from hungrezy_ml.utils.reproducibility import make_rng, seed_everything


def test_same_seed_same_numbers():
    a = make_rng(7).random(1000)
    b = make_rng(7).random(1000)
    np.testing.assert_array_equal(a, b)


def test_different_seed_different_numbers():
    assert not np.array_equal(make_rng(1).random(100), make_rng(2).random(100))


def test_generators_are_independent():
    # Drawing from one generator must not change what another one produces.
    g1, g2 = make_rng(3), make_rng(3)
    g1.random(500)
    np.testing.assert_array_equal(g2.random(10), make_rng(3).random(10))


def test_seed_everything_seeds_global_state():
    seed_everything(11)
    first = (random.random(), np.random.rand())  # noqa: NPY002
    seed_everything(11)
    second = (random.random(), np.random.rand())  # noqa: NPY002
    assert first == second


@pytest.mark.parametrize("bad", [-1, 1.5, "42", None, True])
def test_invalid_seed_rejected(bad):
    with pytest.raises(ValueError):
        make_rng(bad)
