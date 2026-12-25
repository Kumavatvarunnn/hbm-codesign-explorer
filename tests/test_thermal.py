import numpy as np
import pytest

from hbm_codesign.benchmarks import (
    SONG2025,
    compare_song,
    slab_error,
    solver_agreement,
    spreading_error,
)
from hbm_codesign.model import Scenario, build_stack
from hbm_codesign.thermal import Layer, ModalSolver, Stack


def test_slab_matches_exact_solution_at_second_order():
    assert slab_error(16) < 0.06
    assert slab_error(8) / slab_error(32) == pytest.approx(16, rel=0.02)


def test_lateral_spreading_converges():
    coarse, fine = spreading_error(16), spreading_error(64)
    assert fine < 2e-5
    assert np.log2(coarse / fine) / 2 > 1.7


def test_two_solvers_agree_and_energy_balances():
    stack = build_stack(Scenario(layers=4, grid=12))
    power = np.random.default_rng(1).random((len(stack.z_cells()[0]), 12, 12)) * 0.01
    diff, imbalance = solver_agreement(stack, power)
    assert diff < 1e-8
    assert imbalance < 1e-10


def test_heat_leaves_through_both_faces():
    stack = Stack((Layer("a", 1e-3, 10.0, cells=4),), 1e-2, 1e-2, 8, 8, 1e3, 20.0, 500.0, 60.0)
    power = np.zeros((4, 8, 8))
    power[1, 2, 5] = 3.0
    diff, imbalance = solver_agreement(stack, power)
    assert diff < 1e-9
    assert imbalance < 1e-10


def test_no_cooling_is_rejected():
    stack = Stack((Layer("a", 1e-3, 10.0),), 1e-2, 1e-2, 8, 8, 0.0, 20.0)
    with pytest.raises(ValueError, match="boundary"):
        ModalSolver(stack)


def test_published_fea_comparison_is_as_documented():
    """Pins the agreement *and* the known 12-high shortfall stated in the README."""
    c = compare_song()
    for n in (4, 8):
        assert np.abs(np.subtract(c.predicted[n], SONG2025[n])).max() < 2.5
    low, high = np.subtract(c.predicted[12], SONG2025[12])
    assert abs(low) < 1.0
    assert -14.0 < high < -11.0
