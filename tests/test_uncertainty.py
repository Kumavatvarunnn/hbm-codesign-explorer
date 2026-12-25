import numpy as np
import pytest

from hbm_codesign import Scenario
from hbm_codesign.model import perturbed
from hbm_codesign.parameters import BONDS, PARAMS
from hbm_codesign.uncertainty import SPREADS, latin_hypercube, study


def test_latin_hypercube_fills_every_slice_once():
    x = latin_hypercube(50, 4, seed=3)
    for column in x.T:
        assert sorted((column * 50).astype(int)) == list(range(50))


def test_perturbed_restores_parameters_even_after_an_error():
    params, bonds = dict(PARAMS), dict(BONDS)
    with pytest.raises(RuntimeError), perturbed({"r_beol": 9.0}, {"k_tim": 0.5}, 2.0):
        assert PARAMS["r_beol"].value == 9.0
        assert BONDS["Micro-bump"][1] == pytest.approx(2 * bonds["Micro-bump"][1])
        raise RuntimeError
    assert params == PARAMS
    assert bonds == BONDS


def test_study_is_repeatable_and_ordered_as_physics_requires():
    a = study(Scenario(), samples=12, seed=5)
    b = study(Scenario(), samples=12, seed=5)
    for bond in BONDS:
        np.testing.assert_array_equal(a.bandwidth[bond], b.bandwidth[bond])
    assert (a.hybrid_gain >= -1e-9).all()  # lower joint resistance can never hurt
    energy = a.inputs[:, [s.key for s in SPREADS].index("energy_scale")]
    assert np.corrcoef(energy, a.bandwidth["Micro-bump"])[0, 1] < 0


def test_study_can_be_cancelled():
    assert study(Scenario(), samples=10, progress=lambda done: done < 2) is None
