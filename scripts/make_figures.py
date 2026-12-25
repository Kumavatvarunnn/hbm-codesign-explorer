"""Regenerate every image in docs/images. Run with QT_QPA_PLATFORM=offscreen on a server."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_SCALE_FACTOR", "1.5")

from matplotlib.figure import Figure  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from hbm_codesign import plots  # noqa: E402
from hbm_codesign.benchmarks import SONG2025, compare_song, spreading_error  # noqa: E402
from hbm_codesign.gui.app import STYLE, MainWindow  # noqa: E402
from hbm_codesign.model import Scenario  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"


def validation_figure() -> None:
    th = plots.LIGHT
    fig = Figure(figsize=(10, 4))
    plots._start(fig, th)
    a, b = fig.subplots(1, 2)
    c = compare_song()
    n = list(SONG2025)
    for k, (name, color) in enumerate((("minimum", th.series[0]), ("maximum", th.series[1]))):
        a.plot(n, [SONG2025[i][k] for i in n], "o", ms=8, color=color, label=f"Paper {name}")
        a.plot(n, [c.predicted[i][k] for i in n], color=color, lw=2, label=f"This model {name}")
    a.axvspan(11, 13, color=th.grid, zorder=0)
    a.text(12, 48, "held out", ha="center", color=th.ink2, fontsize=8.5)
    a.set_xticks(n, [f"{i}-high" for i in n])
    a.set_ylim(45, 112)
    plots._style(a, th, "Against a published finite-element study", "", "Die temperature (°C)")
    plots._legend(a, th, loc="upper left")
    grids = np.array([8, 16, 32, 64])
    err = [spreading_error(int(g)) for g in grids]
    b.loglog(grids, err, "o-", color=th.series[0], lw=2, ms=6, label="Model error")
    b.loglog(grids, err[1] * (16 / grids) ** 2, color=th.muted, lw=1.5, label="Second order")
    b.set_xticks(grids, [str(g) for g in grids])
    b.minorticks_off()
    plots._style(b, th, "Against an exact solution", "Cells per side", "Relative error")
    plots._legend(b, th)
    fig.tight_layout(pad=1.6)
    fig.savefig(OUT / "validation.png", dpi=160)


def screenshots() -> None:
    app = QApplication.instance() or QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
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
    shot(7, "gui_sources")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    validation_figure()
    screenshots()
