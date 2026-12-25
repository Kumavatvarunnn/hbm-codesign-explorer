"""Regenerate every image in docs/images. Run with QT_QPA_PLATFORM=offscreen on a server."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_SCALE_FACTOR", "1.5")

from matplotlib.figure import Figure  # noqa: E402
from PySide6.QtGui import QFont  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from hbm_codesign import plots  # noqa: E402
from hbm_codesign.benchmarks import SONG2025, compare_song, spreading_error  # noqa: E402
from hbm_codesign.gui.app import MainWindow, use_light_palette  # noqa: E402
from hbm_codesign.model import Scenario  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"


def validation_figure() -> None:
    fig = Figure(figsize=(9, 3.6))
    plots._start(fig)
    a, b = fig.subplots(1, 2)
    c = compare_song()
    n = list(SONG2025)
    for k, (name, color) in enumerate((("min", plots.BLUE), ("max", plots.RED))):
        a.plot(n, [SONG2025[i][k] for i in n], "o", ms=7, mfc="white", mec=color, mew=1.5,
               label=f"paper, {name}")
        a.plot(n, [c.predicted[i][k] for i in n], color=color, lw=1.4, label=f"model, {name}")
    a.axvspan(11, 13, color="#ececec", zorder=0)
    a.text(12, 47.5, "not fitted", ha="center", fontsize=8.5)
    a.set_xlim(3, 13)
    a.set_ylim(45, 112)
    plots._style(a, "Published finite-element study", "Core dies", "Die temperature (°C)")
    a.set_xticks(n)
    plots._legend(a, loc="upper left")
    grids = np.array([8, 16, 32, 64])
    err = [spreading_error(int(g)) for g in grids]
    b.loglog(grids, err, "o-", color=plots.BLUE, lw=1.4, ms=5, label="model error")
    b.loglog(grids, err[1] * (16 / grids) ** 2, color=plots.INK, lw=0.9, ls=(0, (5, 3)),
             label="second order")
    b.set_xticks(grids, [str(g) for g in grids])
    b.minorticks_off()
    plots._style(b, "Exact solution, cosine source", "Cells per side", "Relative error")
    plots._legend(b)
    fig.savefig(OUT / "validation.png", dpi=160)


def screenshots() -> None:
    app = QApplication.instance() or QApplication([])
    use_light_palette(app)
    app.setFont(QFont("Liberation Sans", 10))  # stands in for the system font on a server
    w = MainWindow()
    w.show()

    def shot(tab: int, name: str) -> None:
        w.tabs.setCurrentIndex(tab)
        for _ in range(5):
            app.processEvents()
        w.grab().save(str(OUT / f"{name}.png"))

    w.load(Scenario(hotspot=2.5))
    shot(0, "gui_overview")
    w.die.setValue(1)
    shot(1, "gui_thermal")
    w.load(Scenario())
    shot(2, "gui_bandwidth")
    shot(3, "gui_design_space")
    w.load(Scenario(name="HBM3 8-high", generation="HBM3", layers=8, rate_gbps=6.4, demand=1.0))
    w.pin()
    w.load(Scenario(name="HBM3E 12-high, bumps", demand=1.0))
    w.pin()
    w.load(Scenario(name="HBM3E 12-high, hybrid", bond="Hybrid bond", demand=1.0))
    w.pin()
    w.load(Scenario(name="HBM4 12-high, hybrid", generation="HBM4", rate_gbps=8.0,
                    bond="Hybrid bond", demand=1.0))
    shot(4, "gui_compare")
    w.load(Scenario(demand=1.0))
    shot(5, "gui_transient")
    w.load(Scenario(demand=0.6))
    shot(6, "gui_sensitivity")
    w.load(Scenario())
    w.run_study()
    shot(7, "gui_uncertainty")
    shot(8, "gui_sources")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    validation_figure()
    screenshots()
