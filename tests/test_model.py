from dataclasses import replace

import numpy as np
import pytest

from hbm_codesign import Scenario, evaluate, sensitivity, sustainable_bandwidth, sweep
from hbm_codesign import parameters as par
from hbm_codesign.bandwidth import activation_ceiling, bandwidth, peak_bandwidth, refresh_loss
from hbm_codesign.model import (
    ThermalRunaway,
    refresh_bands,
    response,
    solve_coupled,
    source_shapes,
)
from hbm_codesign.power import die_weights, power_map
from hbm_codesign.transient import simulate


@pytest.mark.parametrize(("gen", "gbs"), [("HBM3", 819.2), ("HBM4", 2048.0)])
def test_peak_matches_jedec_headline(gen, gbs):
    g = par.GENERATIONS[gen]
    assert peak_bandwidth(g.width_bits, g.rate_gbps) == pytest.approx(gbs)


def test_refresh_loss():
    assert refresh_loss(350, 1, per_bank=False) == pytest.approx(350 / 3900)
    assert refresh_loss(350, 2, per_bank=False) == pytest.approx(700 / 3900)
    assert refresh_loss(350, 2, per_bank=True) == 0.0


def test_activation_ceiling_by_hand():
    # HBM3 8-high, all-bank: tFAW allows 4 activations per 15 ns; 32 banks / 45 ns is higher.
    expected = 32 * (4 / 15) * 4 * 32 * (1 - 350 / 3900)
    assert activation_ceiling("HBM3", 8, 4, 1, False) == pytest.approx(expected)


def test_random_access_is_activation_limited():
    r = bandwidth("HBM3E", 8, 9.2, 1.0, 1.0)
    assert r.limiter == "row activation"
    assert r.delivered < 0.3 * r.peak


def test_power_reproduces_h200_anchor():
    pm = power_map(4520 / 6, 8, 4, 1)
    assert 6 * pm.total == pytest.approx(248.0)


def test_power_parts_sum_to_total():
    pm = power_map(700, 12, 8, 2, gradient=0.4)
    assert pm.total == pytest.approx(pm.data + pm.activation + pm.refresh + pm.background)
    assert die_weights(12, 0.4).sum() == pytest.approx(1)


@pytest.mark.parametrize("grid", [8, 15, 32])
def test_source_shapes_are_normalised_and_on_the_strip(grid):
    tsv, bank = source_shapes(grid, 3.0)
    assert tsv.sum() == pytest.approx(1) and bank.sum() == pytest.approx(1)
    centre = (np.arange(grid) + 0.5) / grid
    assert (tsv.sum(axis=1) * centre).sum() == pytest.approx(0.5)


def test_operating_point_sits_in_its_refresh_band():
    for demand in np.linspace(0, 1, 11):
        r = evaluate(Scenario(demand=float(demand)))
        top = dict(refresh_bands(95.0))[r.refresh_multiplier]
        assert r.t_max <= top + 1e-6
        assert r.power_total == pytest.approx(
            (r.field[-1].mean() - r.stack.t_top) * r.stack.area
            * r.stack.vertical_conductances()[2]
        )


def test_trends():
    base = Scenario(demand=0.5)
    t = lambda **k: evaluate(replace(base, **k)).t_max  # noqa: E731
    assert t(bond="Hybrid bond") < t()
    assert t(cooling="Advanced liquid") < t() < t(cooling="Air heatsink")
    assert t(layers=8) < t(layers=12) < t(layers=16)
    assert t(die_gradient=1.0) < t() < t(die_gradient=-1.0)
    assert t(hotspot=3.0) > t()


def test_throttling_holds_the_limit():
    r = sustainable_bandwidth(Scenario())
    assert r.throttled and r.bandwidth.limiter == "temperature"
    assert r.t_max == pytest.approx(95.0, abs=1e-3)
    assert r.t_unthrottled > 95
    assert r.bandwidth.offered == pytest.approx(r.bandwidth.peak)


def test_infeasible_design_is_reported():
    r = evaluate(Scenario(cooling_r=300, coolant_c=80))
    assert not r.feasible
    assert r.bandwidth.delivered == 0
    assert np.isnan(r.energy_per_bit)


def test_no_steady_state_raises():
    s = Scenario()
    with pytest.raises(ThermalRunaway):
        solve_coupled(response(s), power_map(1e6, 12, 8, 1))


def test_grid_convergence():
    a, b = (evaluate(Scenario(demand=0.6, grid=g)).t_max for g in (32, 64))
    assert abs(a - b) < 0.1


@pytest.mark.parametrize("bad", [
    {"layers": 5}, {"demand": 1.2}, {"bond": "glue"}, {"rate_gbps": 0}, {"cooling_r": -1},
])
def test_bad_scenarios_rejected(bad):
    with pytest.raises(ValueError, match=next(iter(bad))):
        Scenario(**bad)


def test_round_trip_and_unknown_fields():
    s = Scenario(name="x", layers=8)
    assert Scenario.from_dict(s.to_dict()) == s
    with pytest.raises(ValueError, match="nope"):
        Scenario.from_dict({"nope": 1})


def test_sweep_and_sensitivity_leave_inputs_untouched():
    before, bond = dict(par.PARAMS), dict(par.BONDS)
    assert len(sweep(Scenario(), "layers", (4, 8))) == 2
    rows = sensitivity(Scenario(demand=0.5))
    assert rows[0][0] == "Energy per bit"
    assert par.PARAMS == before and par.BONDS == bond


def test_transient_settles_to_steady_state():
    s = Scenario(demand=0.3, grid=16)
    tr = simulate(s, duration=1.5, dt=5e-3, burst_period=10, burst_duty=1.0)
    assert tr.t_max[-1] == pytest.approx(evaluate(s).t_max, abs=0.05)


def test_transient_controller_holds_the_limit():
    tr = simulate(Scenario(demand=1.0, grid=16))
    assert tr.t_max.max() < 97
    assert set(tr.refresh) == {1.0, 2.0}


def test_every_parameter_is_traceable():
    for p in par.PARAMS.values():
        assert p.source in par.SOURCES
        assert p.kind in {"spec", "published", "derived", "assumption"}
