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
from PySide6.QtGui import QAction, QColor, QKeySequence, QPalette  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QSizePolicy,
    QSlider,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import __version__, plots  # noqa: E402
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
from ..uncertainty import SPREADS, Study, study  # noqa: E402

ROW = 24  # table row height in pixels
OUTPUTS = ("State", "Delivered", "Of interface peak", "Peak DRAM", "Below limit by", "Stack power",
           "Peak to sink", "Energy per bit", "Refresh")


@contextmanager
def busy():
    QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        yield
    finally:
        QApplication.restoreOverrideCursor()


class Canvas(FigureCanvasQTAgg):
    def __init__(self) -> None:
        super().__init__(Figure(facecolor="white", dpi=100))
        self.setMinimumSize(420, 300)


def spin(lo: float, hi: float, step: float, decimals: int, suffix: str) -> QDoubleSpinBox:
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setSingleStep(step)
    w.setDecimals(decimals)
    w.setSuffix(suffix)
    w.setKeyboardTracking(False)
    return w


class MainWindow(QMainWindow):
    MAX_PINNED = 6

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("HBM Co-Design Explorer")
        self.resize(1380, 860)
        self.pinned: list[Result] = []
        self.result: Result | None = None
        self._loading = False
        self._stale: set[int] = set()
        self._timer = QTimer(self, singleShot=True, interval=120)
        self._timer.timeout.connect(self.recompute)

        self.study: Study | None = None
        self.tabs = QTabWidget(documentMode=True)
        self.setCentralWidget(self.tabs)
        self._add_dock("Inputs", self._build_inputs())
        self._add_dock("Operating point", self._build_outputs())
        self.status = QLabel()
        self.status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.statusBar().addWidget(self.status, 1)
        self._build_tabs()
        self._build_actions()
        self.tabs.currentChanged.connect(self._draw_tab)
        self.load(Scenario())

    # ---------------------------------------------------------------- construction
    def _add_dock(self, title: str, widget: QWidget) -> None:
        dock = QDockWidget(title, self, objectName=title)
        dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable
                         | QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        dock.setWidget(widget)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
        self.resizeDocks([dock], [325], Qt.Orientation.Horizontal)

    @staticmethod
    def _tree(first: str) -> QTreeWidget:
        tree = QTreeWidget(columnCount=2, alternatingRowColors=True, uniformRowHeights=False)
        tree.setHeaderLabels([first, "Value"])
        tree.setSelectionMode(QTreeWidget.SelectionMode.NoSelection)
        tree.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        tree.setIndentation(12)
        return tree

    def _build_inputs(self) -> QWidget:
        self.w: dict[str, QWidget] = {}
        tree = self._tree("Parameter")

        def combo(items) -> QComboBox:
            c = QComboBox()
            for text, data in items:
                c.addItem(text, data)
            c.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            c.setMinimumContentsLength(8)
            c.currentIndexChanged.connect(self._edited)
            return c

        def group(title: str, rows: list[tuple[str, str, QWidget, str]]) -> None:
            parent = QTreeWidgetItem(tree, [title])
            font = parent.font(0)
            font.setBold(True)
            parent.setFont(0, font)
            parent.setFirstColumnSpanned(True)
            for label, key, widget, tip in rows:
                item = QTreeWidgetItem(parent, [label])
                item.setToolTip(0, tip)
                widget.setToolTip(tip)
                widget.setAccessibleName(label)
                self.w[key] = widget
                tree.setItemWidget(item, 1, widget)
                if isinstance(widget, QDoubleSpinBox):
                    widget.valueChanged.connect(self._edited)
            parent.setExpanded(True)

        same = lambda names: [(n, n) for n in names]  # noqa: E731
        self.name = QLineEdit()
        self.name.textEdited.connect(self._edited)
        refresh = QCheckBox()
        refresh.toggled.connect(self._edited)
        group("Memory", [
            ("Name", "name", self.name, "Used in the comparison and in exports"),
            ("Generation", "generation", combo(same(GENERATIONS)), "Sets width, rate, die density"),
            ("Core dies", "layers", combo([(f"{n}-high", n) for n in STACK_HEIGHTS]),
             "Number of DRAM core dies"),
            ("Pin rate", "rate_gbps", spin(1, 16, 0.1, 1, " Gb/s"), "Per data pin"),
            ("Die bonding", "bond", combo(same(BONDS)),
             "Micro-bump 4.2 or hybrid 1.2 mm²K/W per joint, plus BEOL"),
        ])
        group("Cooling", [
            ("Preset", "cooling", combo(same(COOLING)), "Selecting one loads the next two values"),
            ("Sink resistance", "cooling_r", spin(2, 400, 1, 0, " mm²K/W"), "Above the TIM"),
            ("Coolant", "coolant_c", spin(0, 80, 1, 0, " °C"), "Coolant or ambient"),
            ("Processor adds", "gpu_crosstalk", spin(0, 40, 1, 0, " K"),
             "Rise of the shared sink caused by the neighbouring processor"),
            ("DRAM limit", "t_limit", spin(60, 110, 1, 0, " °C"), "Load is cut above this"),
        ])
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
            ("Per-bank refresh", "per_bank_refresh", refresh, "Off means all-bank refresh"),
        ])
        tree.setColumnWidth(0, 135)
        return tree

    def _build_outputs(self) -> QWidget:
        tree = self._tree("Quantity")
        self.outputs = {name: QTreeWidgetItem(tree, [name, ""]) for name in OUTPUTS}
        tree.setColumnWidth(0, 135)
        tree.setRootIsDecorated(False)
        tree.setIndentation(0)
        height = tree.header().sizeHint().height() + len(OUTPUTS) * (tree.sizeHintForRow(0) + 1)
        tree.setFixedHeight(height + 4)
        return tree

    def _page(self, title: str, draw: Callable[[], None], bar: list[QWidget] | None = None):
        page = QWidget()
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
        self.readout = QLabel("Point at a map to read a temperature")
        self.c_maps, _ = self._page("Thermal maps", self._draw_maps,
                                    [self.die_label, self.die, self.readout])
        self.c_maps.mpl_connect("motion_notify_event", self._hover)
        self.c_bw, _ = self._page("Bandwidth", self._draw_bandwidth)
        self.c_space, _ = self._page("Design space", self._draw_space, [QLabel(
            "Most bandwidth each design holds within the temperature limit, using the "
            "cooling presets")])
        self.c_cmp, box = self._page("Compare", self._draw_compare, [QLabel(
            f"Current scenario plus up to {self.MAX_PINNED} pinned. "
            "Use Pin in the toolbar to add one.")])
        self.table = QTableWidget()
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setMaximumHeight(210)
        self.table.verticalHeader().setDefaultSectionSize(ROW)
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
        self.samples = spin(50, 1000, 50, 0, "")
        self.samples.setValue(200)
        self.run_button = QPushButton("Run")
        self.run_button.clicked.connect(self.run_study)
        self.study_note = QLabel()
        self.c_unc, box = self._page("Uncertainty", self._draw_uncertainty, [
            QLabel("Samples"), self.samples, self.run_button, self.study_note])
        ranges = QTableWidget(len(SPREADS), 3)
        ranges.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        ranges.setHorizontalHeaderLabels(["Input varied", "Range", "Why"])
        for i, sp in enumerate(SPREADS):
            unit = " x" if "factor" in sp.kind or sp.kind == "bond" else ""
            for j, text in enumerate((sp.label, f"{sp.low:g} to {sp.high:g}{unit}", sp.why)):
                ranges.setItem(i, j, QTableWidgetItem(text))
        ranges.verticalHeader().hide()
        ranges.verticalHeader().setDefaultSectionSize(ROW)
        ranges.resizeColumnsToContents()
        ranges.horizontalHeader().setStretchLastSection(True)
        ranges.setMaximumHeight(200)
        box.addWidget(ranges)
        page = QWidget()
        box = QVBoxLayout(page)
        box.addWidget(QLabel("Every model input and its origin. Assumptions are choices made for "
                             "this project, not published facts."))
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
        self.sources.verticalHeader().setDefaultSectionSize(ROW)
        head = self.sources.horizontalHeader()
        head.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        head.setStretchLastSection(True)
        box.addWidget(self.sources)
        self.tabs.addTab(page, "Sources")
        self.drawers.append(lambda: None)

    def _build_actions(self) -> None:
        icon = QStyle.StandardPixmap
        keys = QKeySequence.StandardKey
        file_menu, run_menu, help_menu = (self.menuBar().addMenu(t)
                                          for t in ("&File", "&Scenario", "&Help"))
        bar = self.addToolBar("Main")
        bar.setObjectName("Main")
        bar.setMovable(False)
        bar.setIconSize(bar.iconSize() * 0.75)
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        for menu, text, short, key, pixmap, slot in (
            (file_menu, "&Open scenario...", "Open", keys.Open, icon.SP_DialogOpenButton,
             self.open_file),
            (file_menu, "&Save scenario...", "Save", keys.Save, icon.SP_DialogSaveButton,
             self.save_file),
            (file_menu, "Export &figure...", "Figure", "Ctrl+E", icon.SP_FileIcon,
             self.export_figure),
            (file_menu, "Export &results as CSV...", "CSV", "Ctrl+Shift+E",
             icon.SP_FileDialogDetailedView, self.export_csv),
            (file_menu, "&Quit", "", keys.Quit, None, self.close),
            (run_menu, "&Pin for comparison", "Pin", "Ctrl+P", icon.SP_DialogApplyButton,
             self.pin),
            (run_menu, "&Clear pinned", "Clear pins", "", icon.SP_DialogDiscardButton,
             self.clear_pinned),
            (run_menu, "&Reset inputs", "Reset", "Ctrl+R", icon.SP_BrowserReload,
             lambda: self.load(Scenario())),
            (help_menu, "&About", "", "", None, self.about),
        ):
            action = QAction(text, self)
            action.setShortcut(QKeySequence(key))
            action.triggered.connect(lambda _checked=False, slot=slot: slot())
            menu.addAction(action)
            if short:
                action.setIconText(short)
                action.setIcon(self.style().standardIcon(pixmap))
                if menu is run_menu and short == "Pin":
                    bar.addSeparator()
                bar.addAction(action)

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
        energy = r.energy_per_bit
        state = "Infeasible" if not r.feasible else "Throttled" if r.throttled else "Within limit"
        texts = (state, f"{bw.delivered:,.0f} GB/s", f"{bw.efficiency:.0%} of {bw.peak:,.0f} GB/s",
                 f"{r.t_max:.1f} °C", f"{r.headroom:.1f} K", f"{r.power_total:.1f} W",
                 f"{r.theta:.2f} K/W", f"{energy:.2f} pJ/bit" if energy == energy else "n/a",
                 f"{r.refresh_multiplier:.0f}x, every "
                 f"{val('trefi') / r.refresh_multiplier:,.0f} ns")
        for name, text in zip(OUTPUTS, texts, strict=True):
            self.outputs[name].setText(1, text)
        item = self.outputs["State"]
        font = item.font(1)
        font.setBold(True)
        item.setFont(1, font)
        item.setForeground(1, QColor("#1a1a1a" if state == "Within limit" else "#b3260e"))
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
            return "Infeasible: over the temperature limit even with no traffic. Improve cooling."
        if r.throttled:
            return (f"Throttled by temperature: full load would reach {r.t_unthrottled:.0f} °C, "
                    f"so {bw.offered:,.0f} GB/s offered is cut to {bw.delivered:,.0f} GB/s.")
        text = {"demand": "Meets the offered load",
                "data bus": "Limited by the data bus, not by temperature",
                "row activation": "Limited by row activations: the access pattern reuses rows "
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

    def _draw_uncertainty(self) -> None:
        st = self.study
        if st is None:
            self.study_note.setText("Varies the inputs below together and reruns the design with "
                                    "both bond types.")
            return
        parts = []
        for bond in st.bandwidth:
            low, mid, high = st.percentiles(bond)
            parts.append(f"{bond}: {mid:,.0f} GB/s ({low:,.0f} to {high:,.0f})")
        # Bond, load and name do not affect a study, so changing them does not make it outdated.
        fixed = {"bond": "Micro-bump", "demand": 1.0, "name": ""}
        if replace(st.scenario, **fixed) != replace(self.result.scenario, **fixed):
            parts.append("inputs have changed since this run")
        self.study_note.setText("Median (5th to 95th percentile)  " + ";  ".join(parts))
        plots.uncertainty_figure(self.c_unc.figure, st)
        self.c_unc.draw_idle()

    def run_study(self) -> None:
        self._timer.stop()
        self.recompute()
        if self.result is None:
            return
        n = int(self.samples.value())
        dialog = QProgressDialog("Sampling inputs...", "Cancel", 0, n, self)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        dialog.setMinimumDuration(400)

        def progress(done: int) -> bool:
            dialog.setValue(done)
            return done == n or not dialog.wasCanceled()

        result = study(self.result.scenario, n, progress=progress)
        dialog.close()
        if result is not None:
            self.study = result
            self._draw_uncertainty()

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

    def about(self) -> None:
        QMessageBox.about(self, "About HBM Co-Design Explorer",
                          f"HBM Co-Design Explorer {__version__}\n\nSteady and transient thermal "
                          "model of HBM stacks, coupled to power, refresh and bandwidth.\n\n"
                          "A model, not a measurement. See the Sources tab.")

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


def use_light_palette(app: QApplication) -> None:
    """Keep the window light, because the plots are drawn on white."""
    hints = app.styleHints()
    if hasattr(hints, "setColorScheme"):  # Qt 6.8 or later
        hints.setColorScheme(Qt.ColorScheme.Light)
    elif app.palette().color(QPalette.ColorRole.Window).lightness() < 128:
        app.setStyle("Fusion")
        app.setPalette(app.style().standardPalette())


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    use_light_palette(app)
    window = MainWindow()
    window.show()
    if "--screenshot" in sys.argv[:-1]:  # used to check the packaged build
        path = sys.argv[sys.argv.index("--screenshot") + 1]
        QTimer.singleShot(1500, lambda: app.exit(0 if window.grab().save(path) else 1))
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
