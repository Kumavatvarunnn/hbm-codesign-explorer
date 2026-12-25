"""Desktop interface."""

from __future__ import annotations

import csv
import json
import sys
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("QtAgg")

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PySide6.QtCore import Qt, QTimer  # noqa: E402
from PySide6.QtGui import QAction, QKeySequence  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .. import plots  # noqa: E402
from ..model import Result, Scenario, evaluate, sensitivity  # noqa: E402
from ..parameters import (  # noqa: E402
    BONDS,
    COOLING,
    GENERATIONS,
    PARAMS,
    SOURCES,
    STACK_HEIGHTS,
    WORKLOADS,
    val,
)
from ..transient import simulate  # noqa: E402

STYLE = """
* { font-family: 'Segoe UI', 'Inter', 'Noto Sans', sans-serif; font-size: 13px; color: #efefef; }
QMainWindow, QWidget { background: #0f0f10; }
QGroupBox { background: #191919; border: 1px solid #2a2a2a; border-radius: 8px;
  margin-top: 20px; padding: 2px 2px 2px 2px; }
QGroupBox::title { subcontrol-origin: margin; left: 4px; color: #9c9c9c; }
QGroupBox QLabel, QGroupBox QCheckBox { background: transparent; }
QFrame#tile { background: #191919; border: 1px solid #2a2a2a; border-radius: 8px; }
QFrame#tile QLabel { background: transparent; }
QLabel#tileName, QLabel#hint { color: #9c9c9c; font-size: 12px; }
QLabel#tileValue { font-size: 23px; font-weight: 600; }
QLabel#status { border-radius: 8px; padding: 9px 12px; background: #191919; }
QComboBox, QDoubleSpinBox, QLineEdit { background: #242424; border: 1px solid #3a3a3a;
  border-radius: 5px; padding: 4px 6px; min-height: 20px; }
QComboBox QAbstractItemView { background: #242424; selection-background-color: #1757ac; }
QPushButton { background: #242424; border: 1px solid #3a3a3a; border-radius: 6px;
  padding: 6px 14px; }
QPushButton:hover { background: #303030; }
QPushButton#primary { background: #1b64be; border-color: #1b64be; }
QPushButton#primary:hover { background: #257de0; }
QPushButton:focus, QComboBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {
  border-color: #338ced; }
QTabWidget::pane { border: 1px solid #2a2a2a; border-radius: 8px; background: #191919; }
QTabBar::tab { background: transparent; color: #9c9c9c; padding: 8px 13px; }
QTabBar::tab:selected { color: #efefef; border-bottom: 2px solid #338ced; }
QWidget#page { background: #191919; }
QWidget#page QLabel { background: transparent; }
QTableWidget { background: #191919; gridline-color: #2a2a2a; border: none;
  selection-background-color: #1757ac; }
QHeaderView::section { background: #242424; color: #9c9c9c; border: none; padding: 6px; }
QScrollArea { border: none; }
QScrollBar:vertical { background: transparent; width: 9px; margin: 0; }
QScrollBar:horizontal { background: transparent; height: 9px; margin: 0; }
QScrollBar::handle { background: #474747; border-radius: 4px; min-height: 30px; min-width: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QSlider { background: transparent; min-height: 20px; }
QSlider::groove:horizontal { background: #3a3a3a; height: 4px; border-radius: 2px; }
QSlider::handle:horizontal { background: #338ced; width: 14px; margin: -5px 0; border-radius: 7px; }
QMenuBar, QMenu { background: #191919; }
QMenu::item:selected, QMenuBar::item:selected { background: #1757ac; }
"""


@contextmanager
def busy():
    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        yield
    finally:
        QApplication.restoreOverrideCursor()


class Tile(QFrame):
    """Name, headline value and one line of context."""

    def __init__(self, name: str):
        super().__init__(objectName="tile")
        box = QVBoxLayout(self)
        box.setContentsMargins(12, 8, 12, 8)
        box.setSpacing(1)
        self.value = QLabel("-", objectName="tileValue")
        self.hint = QLabel("", objectName="hint")
        for w in (QLabel(name, objectName="tileName"), self.value, self.hint):
            box.addWidget(w)

    def show_value(self, value: str, hint: str) -> None:
        self.value.setText(value)
        self.hint.setText(hint)


class Canvas(FigureCanvasQTAgg):
    def __init__(self) -> None:
        super().__init__(Figure(facecolor=plots.DARK.surface, dpi=100))
        self.setMinimumSize(420, 300)


def spin(lo: float, hi: float, step: float, decimals: int, suffix: str) -> QDoubleSpinBox:
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setSingleStep(step)
    w.setDecimals(decimals)
    w.setSuffix(suffix)
    return w


class MainWindow(QMainWindow):
    MAX_PINNED = 6

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("HBM Thermal & Performance Co-Design Explorer")
        self.resize(1380, 860)
        self.pinned: list[Result] = []
        self.result: Result | None = None
        self._loading = False
        self._stale: set[int] = set()
        self._timer = QTimer(self, singleShot=True, interval=120)
        self._timer.timeout.connect(self.recompute)

        root = QWidget()
        self.setCentralWidget(root)
        outer = QHBoxLayout(root)
        outer.setContentsMargins(12, 8, 12, 12)
        outer.setSpacing(12)
        outer.addWidget(self._build_controls())
        right = QVBoxLayout()
        right.setSpacing(10)
        outer.addLayout(right, 1)
        tiles = QHBoxLayout()
        self.tiles = {n: Tile(n) for n in ("Delivered bandwidth", "Peak DRAM temperature",
                                           "Stack power", "Energy per bit", "Refresh rate")}
        for t in self.tiles.values():
            tiles.addWidget(t, 1)
        right.addLayout(tiles)
        self.status = QLabel("", objectName="status")
        self.status.setWordWrap(True)
        right.addWidget(self.status)
        self.tabs = QTabWidget()
        right.addWidget(self.tabs, 1)
        self._build_tabs()
        self._build_menu()
        self.tabs.currentChanged.connect(self._draw_tab)
        self.load(Scenario())

    # ---------------------------------------------------------------- construction
    def _build_controls(self) -> QWidget:
        self.w: dict[str, QWidget] = {}
        inner = QWidget()
        col = QVBoxLayout(inner)
        col.setContentsMargins(0, 0, 8, 0)

        def combo(items) -> QComboBox:
            c = QComboBox()
            for text, data in items:
                c.addItem(text, data)
            c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            c.setMinimumContentsLength(8)
            c.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            c.currentIndexChanged.connect(self._edited)
            return c

        def group(title: str, rows: list[tuple[str, str, QWidget, str]]) -> None:
            box = QGroupBox(title)
            form = QFormLayout(box)
            form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
            for label, key, widget, tip in rows:
                widget.setToolTip(tip)
                self.w[key] = widget
                form.addRow(label, widget)
                if isinstance(widget, QDoubleSpinBox):
                    widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                    widget.valueChanged.connect(self._edited)
            col.addWidget(box)

        same = lambda names: [(n, n) for n in names]  # noqa: E731
        self.name = QLineEdit()
        self.name.textEdited.connect(self._edited)
        group("Scenario", [("Name", "name", self.name, "Used in the comparison and in exports")])
        group("Memory", [
            ("Generation", "generation", combo(same(GENERATIONS)), "Sets width, rate, die density"),
            ("Stack height", "layers", combo([(f"{n}-high", n) for n in STACK_HEIGHTS]),
             "Number of DRAM core dies"),
            ("Pin rate", "rate_gbps", spin(1, 16, 0.1, 1, " Gb/s"), "Per data pin"),
            ("Die bonding", "bond", combo(same(BONDS)),
             "Micro-bump 4.2 or hybrid 1.2 mm²K/W per joint, plus BEOL"),
        ])
        group("Cooling", [
            ("Solution", "cooling", combo(same(COOLING)), "Selecting one loads its two values"),
            ("Resistance", "cooling_r", spin(2, 400, 1, 0, " mm²K/W"), "Above the TIM"),
            ("Coolant", "coolant_c", spin(0, 80, 1, 0, " °C"), "Coolant or ambient"),
            ("Processor adds", "gpu_crosstalk", spin(0, 40, 1, 0, " K"),
             "Rise of the shared sink caused by the neighbouring processor"),
            ("DRAM limit", "t_limit", spin(60, 110, 1, 0, " °C"), "Load is cut above this"),
        ])
        refresh = QCheckBox("Per-bank refresh")
        refresh.toggled.connect(self._edited)
        group("Workload", [
            ("Offered load", "demand", spin(0, 100, 5, 0, " %"), "Share of interface peak"),
            ("Access pattern", "workload",
             combo([(f"{n} ({v:.0f} reads/row)", n) for n, v in WORKLOADS.items()]),
             "Reads served per row activation"),
            ("Die placement", "die_gradient", spin(-1, 1, 0.25, 2, ""),
             "-1 sends traffic to the bottom dies, +1 to the top dies"),
            ("Bank hotspot", "hotspot", spin(1, 6, 0.5, 1, " x"),
             "Power density of one bank quadrant relative to the others"),
            ("Energy scale", "energy_scale", spin(0.3, 2, 0.05, 2, " x"),
             "Scales the measured H200 energy per bit"),
            ("", "per_bank_refresh", refresh, "Off means all-bank refresh"),
        ])
        col.addStretch(1)
        pin = QPushButton("Pin for comparison", objectName="primary")
        pin.clicked.connect(self.pin)
        reset = QPushButton("Reset")
        reset.clicked.connect(lambda: self.load(Scenario()))
        row = QHBoxLayout()
        row.addWidget(pin, 1)
        row.addWidget(reset)
        holder = QWidget()
        holder.setFixedWidth(335)
        v = QVBoxLayout(holder)
        v.setContentsMargins(0, 0, 0, 0)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(inner)
        v.addWidget(area, 1)
        v.addLayout(row)
        return holder

    def _page(self, title: str, draw: Callable[[], None], bar: list[QWidget] | None = None):
        page = QWidget(objectName="page")
        box = QVBoxLayout(page)
        if bar:
            row = QHBoxLayout()
            for w in bar:
                row.addWidget(w, 1 if isinstance(w, QSlider) else 0)
            if not any(isinstance(w, QSlider) for w in bar):
                row.addStretch(1)
            box.addLayout(row)
        canvas = Canvas()
        box.addWidget(canvas, 1)
        self.tabs.addTab(page, title)
        self.drawers.append(draw)
        return canvas, box

    def _build_tabs(self) -> None:
        self.drawers: list[Callable[[], None]] = []
        self.c_over, _ = self._page("Overview", self._draw_overview)
        self.die = QSlider(Qt.Orientation.Horizontal, minimum=1)
        self.die_label = QLabel()
        self.die.valueChanged.connect(self._draw_maps)
        self.readout = QLabel("Point at a map to read a temperature", objectName="hint")
        self.c_maps, _ = self._page("Thermal maps", self._draw_maps,
                                    [self.die_label, self.die, self.readout])
        self.c_maps.mpl_connect("motion_notify_event", self._hover)
        self.c_bw, _ = self._page("Bandwidth", self._draw_bandwidth)
        self.c_space, _ = self._page("Design space", self._draw_space, [QLabel(
            "Most bandwidth each design holds within the temperature limit, using the "
            "cooling presets", objectName="hint")])
        clear = QPushButton("Clear pinned")
        clear.clicked.connect(self.clear_pinned)
        self.c_cmp, box = self._page("Compare", self._draw_compare, [clear, QLabel(
            f"Current scenario plus up to {self.MAX_PINNED} pinned", objectName="hint")])
        self.table = QTableWidget()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setMaximumHeight(230)
        box.addWidget(self.table)
        self.period = spin(20, 2000, 20, 0, " ms")
        self.period.setValue(400)
        self.duty = spin(5, 100, 5, 0, " %")
        self.duty.setValue(60)
        for w in (self.period, self.duty):
            w.editingFinished.connect(self._draw_transient)
        self.c_tr, _ = self._page("Transient", self._draw_transient, [
            QLabel("Burst period"), self.period, QLabel("Duty"), self.duty])
        self.c_sens, _ = self._page("Sensitivity", self._draw_sensitivity)
        page = QWidget(objectName="page")
        box = QVBoxLayout(page)
        box.addWidget(QLabel("Every model input and its origin. Assumptions are choices made for "
                             "this project, not published facts.", objectName="hint"))
        self.sources = QTableWidget(len(PARAMS), 5)
        self.sources.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.sources.setHorizontalHeaderLabels(["Parameter", "Value", "Kind", "Source", "Note"])
        for i, p in enumerate(PARAMS.values()):
            cells = (p.name, f"{p.value:.4g} {p.unit}".removesuffix(" -"), p.kind,
                     "" if p.source == "Author" else p.source, p.note)
            for j, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setToolTip(SOURCES[p.source])
                self.sources.setItem(i, j, item)
        self.sources.verticalHeader().hide()
        head = self.sources.horizontalHeader()
        head.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        head.setStretchLastSection(True)
        box.addWidget(self.sources)
        self.tabs.addTab(page, "Sources")
        self.drawers.append(lambda: None)

    def _build_menu(self) -> None:
        menu = self.menuBar().addMenu("&File")
        for text, key, slot in (
            ("&Open scenario...", QKeySequence.StandardKey.Open, self.open_file),
            ("&Save scenario...", QKeySequence.StandardKey.Save, self.save_file),
            ("Export &figure...", QKeySequence("Ctrl+E"), self.export_figure),
            ("Export &results as CSV...", QKeySequence("Ctrl+Shift+E"), self.export_csv),
            ("&Quit", QKeySequence.StandardKey.Quit, self.close),
        ):
            action = QAction(text, self)
            action.setShortcut(key)
            action.triggered.connect(slot)
            menu.addAction(action)

    # ---------------------------------------------------------------- scenario <-> widgets
    def load(self, s: Scenario) -> None:
        """Show a scenario in the controls and evaluate it."""
        self._loading = True
        values = s.to_dict() | {"cooling_r": s.sink_r, "demand": 100 * s.demand,
                                "coolant_c": s.sink_temp - s.gpu_crosstalk}
        for key, widget in self.w.items():
            if isinstance(widget, QComboBox):
                widget.setCurrentIndex(widget.findData(values[key]))
            elif isinstance(widget, QDoubleSpinBox):
                widget.setValue(values[key])
            elif isinstance(widget, QCheckBox):
                widget.setChecked(values[key])
            else:
                widget.setText(values[key])
        self._base = s
        self._loading = False
        self.recompute()

    def scenario(self) -> Scenario:
        """Scenario described by the controls."""
        out = {}
        for key, widget in self.w.items():
            if isinstance(widget, QComboBox):
                out[key] = widget.currentData()
            elif isinstance(widget, QDoubleSpinBox):
                out[key] = widget.value()
            elif isinstance(widget, QCheckBox):
                out[key] = widget.isChecked()
            else:
                out[key] = widget.text().strip() or "Untitled"
        out["demand"] /= 100
        return replace(self._base, **out)

    def _edited(self, *_args) -> None:
        if self._loading:
            return
        sender = self.sender()
        self._loading = True
        if sender is self.w["generation"]:
            self.w["rate_gbps"].setValue(GENERATIONS[sender.currentData()].rate_gbps)
        if sender is self.w["cooling"]:
            r, temp = COOLING[sender.currentData()]
            self.w["cooling_r"].setValue(r)
            self.w["coolant_c"].setValue(temp)
        if sender in (self.w["generation"], self.w["layers"]):
            self.name.setText(f"{self.w['generation'].currentData()} "
                              f"{self.w['layers'].currentText()}")
        self._loading = False
        self._timer.start()

    # ---------------------------------------------------------------- results
    def recompute(self) -> None:
        try:
            r = evaluate(self.scenario())
        except (ValueError, RuntimeError) as exc:
            self.status.setText(f"Cannot evaluate this scenario: {exc}")
            return
        self.result = r
        bw = r.bandwidth
        self.tiles["Delivered bandwidth"].show_value(
            f"{bw.delivered:,.0f} GB/s", f"{bw.efficiency:.0%} of {bw.peak:,.0f} GB/s peak")
        side = f"{r.headroom:.1f} K below limit" if r.headroom > 0.05 else "at or above the limit"
        self.tiles["Peak DRAM temperature"].show_value(f"{r.t_max:.1f} °C", side)
        self.tiles["Stack power"].show_value(f"{r.power_total:.1f} W",
                                             f"{r.theta:.2f} K/W peak to sink")
        energy = r.energy_per_bit
        self.tiles["Energy per bit"].show_value(
            f"{energy:.2f} pJ" if energy == energy else "-", "all stack power included")
        self.tiles["Refresh rate"].show_value(
            f"{r.refresh_multiplier:.0f}x", f"every {val('trefi') / r.refresh_multiplier:,.0f} ns")
        self.status.setText(self._status_text(r))
        self.die.blockSignals(True)
        self.die.setMaximum(r.scenario.layers)
        self.die.blockSignals(False)
        self._stale = set(range(self.tabs.count()))
        self._draw_tab(self.tabs.currentIndex())

    @staticmethod
    def _status_text(r: Result) -> str:
        s, bw = r.scenario, r.bandwidth
        if not r.feasible:
            return "✖ Infeasible: over the temperature limit even with no traffic. Improve cooling."
        if r.throttled:
            return (f"▲ Throttled by temperature: full load would reach {r.t_unthrottled:.0f} °C, "
                    f"so {bw.offered:,.0f} GB/s offered is cut to {bw.delivered:,.0f} GB/s.")
        text = {"demand": "● Meets the offered load",
                "data bus": "● Limited by the data bus, not by temperature",
                "row activation": "● Limited by row activations: the access pattern reuses rows "
                "too little"}[bw.limiter]
        if r.refresh_multiplier > 1:
            text += f". Above 85 °C, so refresh runs at {r.refresh_multiplier:.0f}x"
        return f"{text}. Limit {s.t_limit:.0f} °C."

    def _draw_tab(self, index: int) -> None:
        if self.result is None or index not in self._stale:
            return
        self._stale.discard(index)
        with busy():
            self.drawers[index]()

    def _draw_overview(self) -> None:
        plots.overview(self.c_over.figure, self.result)
        self.c_over.draw_idle()

    def _draw_maps(self, *_args) -> None:
        if self.result is None:
            return
        die = self.die.value()
        self.die_label.setText(f"Core die {die} of {self.result.scenario.layers}")
        plots.thermal_maps(self.c_maps.figure, self.result, die - 1)
        self.c_maps.draw_idle()

    def _hover(self, event) -> None:
        r = self.result
        axes = self.c_maps.figure.axes
        if r is None or event.inaxes is None or event.inaxes not in axes[:2]:
            self.readout.setText("Point at a map to read a temperature")
            return
        if event.inaxes is axes[0]:
            n = r.stack.nx
            i = min(n - 1, int(event.xdata / (r.stack.lx * 1e3) * n))
            j = min(n - 1, int(event.ydata / (r.stack.ly * 1e3) * n))
            temp = r.field[r.core_cells[self.die.value() - 1], j, i]
            self.readout.setText(f"x {event.xdata:.1f}, y {event.ydata:.1f} mm: {temp:.1f} °C")
        else:
            value = axes[1].collections[0].get_cursor_data(event)
            if value is not None and len(value):
                self.readout.setText(f"Height {event.ydata:.0f} µm: {float(value[0]):.1f} °C")

    def _draw_bandwidth(self) -> None:
        plots.bandwidth_figure(self.c_bw.figure, self.result)
        self.c_bw.draw_idle()

    def _draw_space(self) -> None:
        s = self.result.scenario
        data = plots.compute_design_space(s, STACK_HEIGHTS, COOLING, BONDS)
        plots.design_space(self.c_space.figure, data, list(COOLING), STACK_HEIGHTS,
                           self.result.bandwidth.peak)
        self.c_space.draw_idle()

    def compared(self) -> list[Result]:
        return [*self.pinned, self.result]

    def _draw_compare(self) -> None:
        results = self.compared()
        plots.comparison(self.c_cmp.figure, results)
        self.c_cmp.draw_idle()
        rows = [result_row(r) for r in results]
        self.table.setColumnCount(len(rows[0]))
        self.table.setHorizontalHeaderLabels(list(rows[0]))
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, v in enumerate(row.values()):
                self.table.setItem(i, j, QTableWidgetItem(str(v)))
        self.table.resizeColumnsToContents()

    def _draw_transient(self) -> None:
        if self.result is None:
            return
        period = self.period.value() / 1e3
        with busy():
            tr = simulate(self.result.scenario, duration=max(0.2, 2.5 * period),
                          dt=max(5e-4, period / 200), burst_period=period,
                          burst_duty=self.duty.value() / 100)
        plots.transient_figure(self.c_tr.figure, tr, self.result.scenario.t_limit)
        self.c_tr.draw_idle()

    def _draw_sensitivity(self) -> None:
        plots.sensitivity_figure(self.c_sens.figure, sensitivity(self.result.scenario))
        self.c_sens.draw_idle()

    # ---------------------------------------------------------------- actions
    def pin(self) -> None:
        self._timer.stop()
        self.recompute()
        if self.result is None:
            return
        if len(self.pinned) >= self.MAX_PINNED:
            self.status.setText(f"Only {self.MAX_PINNED} scenarios can be pinned. Clear some.")
            return
        self.pinned.append(self.result)
        self._stale.add(self.tabs.indexOf(self.c_cmp.parentWidget()))
        self._draw_tab(self.tabs.currentIndex())
        self.status.setText(f"Pinned \"{self.result.scenario.name}\" ({len(self.pinned)} pinned). "
                            "Change the inputs, then open Compare.")

    def clear_pinned(self) -> None:
        self.pinned.clear()
        self._draw_compare()

    def _guard(self, action: Callable[[], None]) -> None:
        try:
            action()
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "That did not work", str(exc))

    def open_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open scenario", "", "Scenario (*.json)")
        if path:
            self._guard(lambda: self.load(Scenario.from_dict(
                json.loads(Path(path).read_text(encoding="utf-8")))))

    def save_file(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save scenario", "scenario.json",
                                              "Scenario (*.json)")
        if path:
            self._guard(lambda: Path(path).write_text(
                json.dumps(self.scenario().to_dict(), indent=2), encoding="utf-8"))

    def export_figure(self) -> None:
        canvases = self.tabs.currentWidget().findChildren(Canvas)
        if not canvases:
            self.status.setText("This tab has no figure to export.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export figure", "figure.png",
                                              "PNG (*.png);;SVG (*.svg)")
        if path:
            self._guard(lambda: canvases[0].figure.savefig(path, dpi=200))

    def export_csv(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export results", "results.csv", "CSV (*.csv)")
        if path:
            self._guard(lambda: write_csv(path, self.compared()))


def result_row(r: Result) -> dict[str, object]:
    """One flat record per scenario, for the table and CSV."""
    s = r.scenario
    return {
        "Scenario": s.name, "Capacity (GB)": round(s.capacity_gb), "Bond": s.bond,
        "Cooling (mm2K/W)": round(s.sink_r), "Offered (GB/s)": round(r.bandwidth.offered),
        "Delivered (GB/s)": round(r.bandwidth.delivered), "Limited by": r.bandwidth.limiter,
        "Peak DRAM (C)": round(r.t_max, 1), "Power (W)": round(r.power_total, 1),
        "pJ/bit": round(r.energy_per_bit, 2), "Refresh": f"{r.refresh_multiplier:.0f}x",
    }


def write_csv(path: str | Path, results: list[Result]) -> None:
    rows = [result_row(r) for r in results]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
