"""Figures used by the desktop interface and the documentation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import matplotlib
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import AutoMinorLocator, MaxNLocator, PercentFormatter

from .model import Result, Scenario, evaluate
from .parameters import val
from .transient import TransientResult
from .uncertainty import Study

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 9,
    "mathtext.fontset": "stixsans",
})

BLUE, RED, GREY, INK = "#1f5fa8", "#c8401e", "#8a8a8a", "#1a1a1a"
HEAT = matplotlib.colormaps["inferno"]
BOND_COLOR = {"Micro-bump": BLUE, "Hybrid bond": RED}


def _style(ax, title: str = "", xlabel: str = "", ylabel: str = "", grid: str = "both",
           minor: str = "") -> None:
    """Boxed axes with inward ticks on all sides, as in a printed paper."""
    ax.set_title(title, fontsize=9.5, fontweight="bold", color=INK, pad=6)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(which="both", direction="in", top=True, right=True, labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color="#c8c8c8", linewidth=0.5, linestyle=(0, (1, 2)))
    if minor in ("x", "both"):
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    if minor in ("y", "both"):
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))


def _legend(ax, **kw) -> None:
    box = ax.legend(fontsize=8.5, fancybox=False, framealpha=1, edgecolor="#777777",
                    borderpad=0.5, **kw)
    box.get_frame().set_linewidth(0.6)


def _start(fig: Figure) -> None:
    fig.clear()
    fig.set_facecolor("white")
    fig.set_layout_engine("constrained", w_pad=0.08, h_pad=0.08)


def _plan(ax, r: Result, die: int, limits=None):
    """Plan view of core die ``die`` (0 is next to the base die) with isotherms."""
    data = r.field[r.core_cells[die]]
    edge = r.stack.lx * 1e3
    lo, hi = limits or (data.min(), data.max())
    im = ax.imshow(data, origin="lower", extent=(0, edge, 0, edge), cmap=HEAT, vmin=lo, vmax=hi)
    if np.ptp(data) > 0.5:
        x = (np.arange(r.stack.nx) + 0.5) * edge / r.stack.nx
        lines = ax.contour(x, x, data, levels=MaxNLocator(6).tick_values(data.min(), data.max()),
                           colors="white", linewidths=0.6)
        ax.clabel(lines, fontsize=7.5, fmt="%g")
    _style(ax, f"Core die {die + 1}, plan view", "x (mm)", "y (mm)", grid="")
    return im


def _layer_edges(r: Result) -> np.ndarray:
    dz, _, _ = r.stack.z_cells()
    return np.concatenate([[0], np.cumsum(dz)]) * 1e6


def _stack_drawing(ax, r: Result, norm: Normalize) -> None:
    """Front elevation, heights to scale, dies filled by their peak temperature."""
    z = 0.0
    n = r.scenario.layers
    for layer in r.stack.layers:
        t = layer.thickness * 1e6
        mid = z + t / 2
        if layer.name.startswith("bond"):
            ax.add_patch(Rectangle((0, z), 1, t, facecolor="#b9b9b9", edgecolor="none"))
        elif layer.name == "tim":
            ax.add_patch(Rectangle((0, z), 1, t, facecolor="white", edgecolor=INK, lw=0.7,
                                   hatch="////"))
            ax.text(-0.04, mid, "TIM", ha="right", va="center", fontsize=8)
        else:
            base = layer.name == "base"
            k = -1 if base else int(layer.name.removeprefix("core"))
            temp = r.base_max if base else r.core_max[k]
            ax.add_patch(Rectangle((0, z), 1, t, facecolor=HEAT(norm(temp)), edgecolor=INK,
                                   lw=0.7))
            if base or n <= 8 or k % 2 == 0 or k == n - 1:
                ax.text(-0.04, mid, "base" if base else f"{k + 1}", ha="right", va="center",
                        fontsize=8)
        z += t
    sink = 0.07 * z
    ax.add_patch(Rectangle((0, z), 1, sink, facecolor="#e4e4e4", edgecolor=INK, lw=0.7))
    ax.text(0.5, z + sink / 2, f"{r.scenario.cooling.lower()}, {r.stack.t_top:.0f} °C",
            ha="center", va="center", fontsize=8)
    ax.set_xlim(-0.24, 1.02)
    ax.set_xticks([])
    ax.tick_params(left=False, labelleft=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Stack (height to scale)", fontsize=9.5, fontweight="bold", color=INK, pad=6)


def overview(fig: Figure, r: Result) -> None:
    """The stack, the temperature through it on the same height axis, and its hottest die."""
    _start(fig)
    a, b, c = fig.subplots(1, 3, width_ratios=(0.75, 1, 1.35))
    b.sharey(a)
    edges = _layer_edges(r)
    mid = 0.5 * (edges[1:] + edges[:-1])
    norm = Normalize(r.field.min(), max(r.field.max(), r.field.min() + 1))
    _stack_drawing(a, r, norm)
    a.set_ylim(0, edges[-1] * 1.07)
    b.plot(r.field.max(axis=(1, 2)), mid, color=RED, lw=1.4, marker="s", ms=3, label="peak")
    b.plot(r.field.mean(axis=(1, 2)), mid, color=BLUE, lw=1.4, marker="o", ms=3, label="mean")
    double, limit = val("refresh_double_temp"), r.scenario.t_limit
    for temp, text, dash in ((double, "2x refresh", (0, (5, 3))), (limit, "limit", "-")):
        b.axvline(temp, color=INK, lw=0.9, ls=dash)
        b.text(temp, edges[-1] * 1.045, f"{text} ", fontsize=8, ha="right", va="center")
    b.set_xlim(min(r.field.mean(axis=(1, 2)).min(), double) - 5,
               max(r.field.max(), limit, double) + 3)
    _style(b, "Temperature through the stack", "Temperature (°C)", "", minor="x")
    b.yaxis.set_label_position("right")
    b.set_ylabel("Height (µm)")
    b.tick_params(labelleft=False, labelright=True)
    _legend(b, loc="lower left")
    im = _plan(c, r, int(np.argmax(r.core_max)), (norm.vmin, norm.vmax))
    fig.colorbar(im, ax=c, shrink=0.8, label="Temperature (°C)")


def thermal_maps(fig: Figure, r: Result, die: int) -> None:
    _start(fig)
    a, b = fig.subplots(1, 2, width_ratios=(1, 1.1))
    lo, hi = r.field[: r.core_cells[-1] + 1].min(), r.field.max()
    _plan(a, r, die, (lo, hi))
    z = _layer_edges(r)
    x = np.linspace(0, r.stack.lx * 1e3, r.stack.nx + 1)
    # Cut through the hottest row, seen from the front.
    row = int(np.unravel_index(np.argmax(r.field[list(r.core_cells)]), (len(r.core_cells),
              r.stack.ny, r.stack.nx))[1])
    b.pcolormesh(x, z, r.field[:, row, :], cmap=HEAT, vmin=lo, vmax=hi)
    _style(b, f"Section at y = {(row + 0.5) * r.stack.ly * 1e3 / r.stack.ny:.1f} mm", "x (mm)",
           "Height (µm, stretched)", grid="")
    cell = r.core_cells[die]
    b.add_patch(Rectangle((0, z[cell]), x[-1], z[cell + 1] - z[cell], fill=False,
                          edgecolor="white", lw=1))
    fig.colorbar(ScalarMappable(Normalize(lo, hi), HEAT), ax=[a, b], shrink=0.8,
                 label="Temperature (°C)")


def bandwidth_figure(fig: Figure, r: Result):
    """Where the peak goes, and delivered bandwidth and temperature against offered load."""
    _start(fig)
    grid = fig.add_gridspec(2, 2, width_ratios=(1.1, 1))
    a = fig.add_subplot(grid[:, 0])
    b, c = fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, 1])
    bw = r.bandwidth
    rows = [("Interface peak", bw.peak), ("After refresh", bw.after_refresh),
            ("After scheduling", bw.after_scheduling), ("Row-activation ceiling",
            bw.activation_ceiling), ("Offered load", bw.offered), ("Delivered", bw.delivered)]
    y = np.arange(len(rows))[::-1]
    ceiling = bw.peak * 1.25
    shown = [min(v, ceiling) for _, v in rows]
    colors = ["#c4c4c4"] * (len(rows) - 1) + [BLUE]
    a.barh(y, shown, height=0.6, color=colors, edgecolor=INK, linewidth=0.6)
    for yi, (_, v), w in zip(y, rows, shown, strict=True):
        a.text(w + bw.peak * 0.015, yi, f"{v:,.0f}" + (" (off scale)" if v > ceiling else ""),
               va="center", fontsize=9)
    a.set_yticks(y, [n for n, _ in rows])
    a.set_xlim(0, bw.peak * 1.75)
    _style(a, f"Bandwidth budget (limited by {bw.limiter})", "GB/s", "", "x")
    loads = np.linspace(0.1, 1.0, 13)
    pts = [evaluate(replace(r.scenario, demand=float(d))) for d in loads]
    offered = loads * bw.peak
    b.plot(offered, offered, color=GREY, lw=1.5, label="Offered")
    b.plot(offered, [p.bandwidth.delivered for p in pts], color=BLUE, lw=1.4,
           label="Delivered")
    _style(b, "Delivered bandwidth", "", "GB/s")
    _legend(b, loc="lower right")
    c.plot(offered, [p.t_max for p in pts], color=RED, lw=1.4)
    c.axhline(r.scenario.t_limit, color=INK, lw=1.2)
    c.text(offered[0], r.scenario.t_limit - 1, "limit", fontsize=8, va="top")
    _style(c, "Peak DRAM temperature", "Offered load (GB/s)", "°C")


def design_space(fig: Figure, data: dict[str, np.ndarray], coolings, heights, peak: float) -> None:
    """Sustainable bandwidth against stack height, one panel per cooling."""
    _start(fig)
    axes = np.atleast_1d(fig.subplots(1, len(coolings), sharey=True))
    bump, hybrid = data["Micro-bump"], data["Hybrid bond"]
    for i, (ax, cooling) in enumerate(zip(axes, coolings, strict=True)):
        ax.axhline(peak, color=INK, lw=0.9, ls=(0, (5, 3)))
        ax.plot(heights, hybrid[i], color=RED, lw=1.4, marker="s", ms=5, label="Hybrid bond")
        ax.plot(heights, bump[i], color=BLUE, lw=1.4, marker="o", ms=5, label="Micro-bump")
        for n, h, m in zip(heights, hybrid[i], bump[i], strict=True):
            ax.annotate(f"{h:,.0f}", (n, h), (3, 6), textcoords="offset points", ha="center",
                        fontsize=8, color=RED if h - m > 0.01 * peak else INK)
            if h - m > 0.01 * peak:
                ax.annotate(f"{m:,.0f}", (n, m), (-5, -11), textcoords="offset points",
                            ha="right", fontsize=8, color=BLUE)
        _style(ax, cooling, "Core dies", "Sustainable bandwidth (GB/s)" if i == 0 else "")
        ax.set_xticks(heights)
        ax.set_xlim(heights[0] - 2, heights[-1] + 2)
        ax.set_ylim(0, peak * 1.12)
    axes[0].text(heights[0] - 1.6, peak * 1.015, "interface peak", fontsize=8, va="bottom")
    _legend(axes[0], loc="lower left")


def comparison(fig: Figure, results: Sequence[Result]) -> None:
    """Small multiples, one measure per panel, so no axis carries two scales."""
    _start(fig)
    axes = fig.subplots(1, 4, sharey=True)
    y = np.arange(len(results))[::-1]
    specs = [("Delivered (GB/s)", lambda r: r.bandwidth.delivered, "{:,.0f}"),
             ("Peak DRAM (°C)", lambda r: r.t_max, "{:.1f}"),
             ("Power (W)", lambda r: r.power_total, "{:.1f}"),
             ("Energy (pJ/bit)", lambda r: r.energy_per_bit, "{:.2f}")]
    for ax, (title, get, fmt) in zip(axes, specs, strict=True):
        v = [get(r) for r in results]
        ax.barh(y, np.nan_to_num(v), height=0.5, color="#9db8d6", edgecolor=INK, linewidth=0.6)
        top = float(np.nan_to_num(v).max()) or 1.0  # an infeasible design delivers nothing
        for yi, vi in zip(y, v, strict=True):
            ax.text(np.nan_to_num(vi) + top * 0.03, yi,
                    "n/a" if np.isnan(vi) else fmt.format(vi), va="center", fontsize=8.5)
        ax.set_xlim(0, top * 1.4)
        ax.set_ylim(-0.7, len(results) - 0.3)
        _style(ax, title, grid="x")
        ax.set_yticks(y, [r.scenario.name for r in results])


def transient_figure(fig: Figure, tr: TransientResult, t_limit: float) -> None:
    _start(fig)
    a, b, c = fig.subplots(3, 1, sharex=True, height_ratios=(1.3, 1.3, 0.7))
    ms = tr.time * 1e3
    a.plot(ms, tr.t_max, color=RED, lw=1.4)
    for temp, text, dash in ((val("refresh_double_temp"), "2x refresh", (0, (5, 3))),
                             (t_limit, "limit", "-")):
        a.axhline(temp, color=INK, lw=0.9, ls=dash)
        a.annotate(text, (1.005, temp), xycoords=("axes fraction", "data"), fontsize=8,
                   va="center")
    a.set_ylim(None, max(tr.t_max.max(), t_limit) + 3)
    _style(a, "", "", "Peak DRAM (°C)")
    b.plot(ms, tr.offered, color=GREY, lw=1.2, ls=(0, (4, 2)), label="offered")
    b.plot(ms, tr.delivered, color=BLUE, lw=1.4, label="delivered")
    b.set_ylim(0, max(tr.offered.max(), 1.0) * 1.4)
    _style(b, "", "", "Bandwidth (GB/s)")
    _legend(b, loc="upper right", ncols=2)
    c.step(ms, tr.refresh, where="post", color=INK, lw=1.4)
    c.set_ylim(0, max(4.4, tr.refresh.max() + 0.4))
    c.set_yticks([1, 2, 4], ["1x", "2x", "4x"])
    for ax in (a, b, c):
        ax.set_xlim(0, ms[-1])
    _style(c, "", "Time (ms)", "Refresh", minor="x")
    fig.align_ylabels([a, b, c])


def sensitivity_figure(fig: Figure, rows, step: float = 0.2) -> None:
    _start(fig)
    ax = fig.subplots()
    y = np.arange(len(rows))[::-1]
    pct = f"{step:.0%}"
    for shift, col, color, sign in ((0.19, 1, BLUE, "-"), (-0.19, 2, RED, "+")):
        ax.barh(y + shift, [r[col] for r in rows], height=0.34, color=color, edgecolor=INK,
                linewidth=0.6, label=f"input {sign}{pct}")
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y, [r[0] for r in rows])
    _style(ax, "Change in peak DRAM temperature at fixed load", "K", "", "x", minor="x")
    _legend(ax, loc="lower right")


def uncertainty_figure(fig: Figure, st: Study) -> None:
    """Chance of sustaining a given bandwidth, and the paired gain from hybrid bonding."""
    _start(fig)
    a, b = fig.subplots(1, 2, width_ratios=(1.35, 1))
    for bond, v in st.bandwidth.items():
        x = np.sort(v)
        n = len(x)
        # Share of samples that sustain at least x: a step down after each sample.
        a.step(np.concatenate([[0], x, [x[-1]]]),
               np.concatenate([[1], 1 - np.arange(n) / n, [0]]),
               where="pre", color=BOND_COLOR[bond], lw=1.6, label=bond)
    a.set_xlim(max(0, 0.9 * min(v.min() for v in st.bandwidth.values())),
               1.04 * max(max(v.max() for v in st.bandwidth.values()), 1.0))
    a.set_ylim(0, 1.02)
    a.yaxis.set_major_formatter(PercentFormatter(1.0))
    _style(a, "Share of samples that sustain at least...", "Bandwidth (GB/s)", "", minor="both")
    _legend(a, loc="lower left")
    gain = st.hybrid_gain
    if len(gain):
        b.hist(100 * gain, bins=20, color="#c9c9c9", edgecolor=INK, linewidth=0.6)
        mid = 100 * np.median(gain)
        b.axvline(mid, color=INK, lw=1.2)
        b.annotate(f"median {mid:.0f}%", (mid, 0.96), (5, 0), textcoords="offset points",
                   xycoords=("data", "axes fraction"), fontsize=8.5, va="top")
    _style(b, "Gain from hybrid bonding, same inputs", "Extra bandwidth (%)", "Samples", "y")


def compute_design_space(base: Scenario, heights, coolings, bonds) -> dict[str, np.ndarray]:
    """Sustainable bandwidth for each combination, using each cooling preset as published."""
    return {
        b: np.array([[evaluate(replace(base, layers=n, bond=b, cooling=c, cooling_r=None,
                                       coolant_c=None, demand=1.0)).bandwidth.delivered
                      for n in heights] for c in coolings])
        for b in bonds
    }
