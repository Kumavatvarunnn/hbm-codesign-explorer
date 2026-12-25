import json

import pytest

from hbm_codesign import Scenario
from hbm_codesign.cli import main

pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
from PySide6.QtGui import QAction  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from hbm_codesign.gui.app import MainWindow, write_csv  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(app):
    w = MainWindow()
    w.show()
    yield w
    w.close()


def test_every_tab_draws(window):
    for i in range(window.tabs.count()):
        window.tabs.setCurrentIndex(i)
    assert not window._stale


def test_controls_round_trip(window):
    s = Scenario(name="t", generation="HBM4", rate_gbps=8.0, layers=16, bond="Hybrid bond",
                 cooling_r=20, coolant_c=30, demand=0.5, hotspot=2, per_bank_refresh=False)
    window.load(s)
    assert window.scenario() == s


def test_editing_updates_dependents_and_result(window):
    before = window.result.t_max
    window.w["cooling"].setCurrentIndex(window.w["cooling"].findData("Advanced liquid"))
    assert window.w["cooling_r"].value() == 15
    window.w["generation"].setCurrentIndex(window.w["generation"].findData("HBM3"))
    assert window.w["rate_gbps"].value() == pytest.approx(6.4)
    window._timer.stop()
    window.recompute()
    assert window.result.t_max < before


def test_stack_height_change_keeps_die_slider_in_range(window):
    window.load(Scenario(layers=16))
    window.tabs.setCurrentIndex(1)
    window.die.setValue(16)
    window.load(Scenario(layers=4))
    assert window.die.value() == 4


def test_pin_limit_and_csv(window, tmp_path):
    for _ in range(window.MAX_PINNED + 1):
        window.pin()
    assert len(window.pinned) == window.MAX_PINNED
    path = tmp_path / "r.csv"
    write_csv(path, window.compared())
    assert len(path.read_text(encoding="utf-8").splitlines()) == window.MAX_PINNED + 2


def test_infeasible_scenario_shows_message(window):
    window.load(Scenario(cooling_r=300, coolant_c=80))
    assert "Infeasible" in window.status.text()
    for i in range(window.tabs.count()):
        window.tabs.setCurrentIndex(i)


def test_uncertainty_tab_runs_and_flags_changed_inputs(window):
    window.samples.setValue(50)
    window.run_button.click()
    assert len(window.study.inputs) == 50
    tab = window.tabs.indexOf(window.c_unc.parentWidget())
    window.load(Scenario(bond="Hybrid bond", demand=0.3))  # the study covers both bonds, any load
    window.tabs.setCurrentIndex(tab)
    assert "changed" not in window.study_note.text()
    window.load(Scenario(layers=8))
    assert "changed" in window.study_note.text()


def test_toolbar_actions_work(window):
    actions = {a.iconText(): a for a in window.findChildren(QAction) if a.iconText()}
    actions["Pin"].trigger()
    assert len(window.pinned) == 1
    actions["Clear pins"].trigger()
    assert not window.pinned
    window.load(Scenario(layers=16))
    actions["Reset"].trigger()
    assert window.scenario().layers == 12


def test_cli(tmp_path, capsys):
    assert main(["run", "--generation", "HBM3", "--layers", "8"]) == 0
    assert "of 819" in capsys.readouterr().out
    path = tmp_path / "s.json"
    path.write_text(json.dumps(Scenario(name="saved").to_dict()))
    assert main(["run", "--file", str(path), "--demand", "0.2"]) == 0
    assert "saved: ok" in capsys.readouterr().out
    path.write_text("{bad")
    assert main(["run", "--file", str(path)]) == 2
    assert main(["run", "--demand", "3"]) == 2
    assert main(["run", "--uncertainty", "4"]) == 0
    assert "hybrid gain" in capsys.readouterr().out
    assert main(["run", "--uncertainty", "1"]) == 2
