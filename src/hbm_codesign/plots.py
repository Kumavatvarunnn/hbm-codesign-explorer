"""Figures shared by the GUI (dark) and the documentation (light)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .model import Result, Scenario, evaluate
from .parameters import val
from .transient import TransientResult


@dataclass(frozen=True)
class Theme:
    surface: str
    ink: str
    ink2: str
    grid: str
    axis: str
    series: tuple[str, ...]
    muted: str
    warning: str
    critical: str
    heat: LinearSegmentedColormap
    blues: LinearSegmentedColormap


DARK = Theme(
    "#191919", "#efefef", "#9c9c9c", "#303030", "#474747",
    ("#338ced", "#e76624", "#00a888"), "#5a5a5a", "#fbb315", "#dc3c3d",
    LinearSegmentedColormap.from_list("heat_d", ["#2b1409", "#8a3a10", "#e76624", "#ffe6d6"]),
    LinearSegmentedColormap.from_list("blue_d", ["#0e2747", "#1757ac", "#338ced", "#b6d5f8"]),
)
LIGHT = Theme(
    "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2",
    ("#257de0", "#f47230", "#00b894"), "#bdbdbd", "#fbb315", "#dc3c3d",
    LinearSegmentedColormap.from_list("heat_l", ["#fff1e8", "#f7a778", "#e05a17", "#6b2503"]),
    LinearSegmentedColormap.from_list("blue_l", ["#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"]),
)


def _style(ax, th: Theme, title: str = "", xlabel: str = "", ylabel: str = "", grid: str = "y"):
    ax.set_facecolor(th.surface)
    ax.set_title(title, loc="left", color=th.ink, fontsize=10.5, pad=8)
    ax.set_xlabel(xlabel, color=th.ink2, fontsize=9)
    ax.set_ylabel(ylabel, color=th.ink2, fontsize=9)
    ax.tick_params(colors=th.ink2, labelsize=8.5, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(th.axis)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=th.grid, linewidth=0.8)


def _legend(ax, th: Theme, **kw):
    ax.legend(frameon=False, fontsize=8.5, labelcolor=th.ink2, **kw)


def _colorbar(fig: Figure, image, ax, th: Theme, label: str):
    bar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.045)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=th.ink2, labelsize=8.5, length=0)
    bar.set_label(label, color=th.ink2, fontsize=9)


def _start(fig: Figure, th: Theme) -> None:
    fig.clear()
    fig.set_facecolor(th.surface)


def draw_plan(fig: Figure, ax, r: Result, die: int, th: Theme, limits=None):
    """Plan-view temperature of core die ``die`` (0 is next to the base die)."""
    data = r.field[r.core_cells[die]]
    edge = r.stack.lx * 1e3
    lo, hi = limits or (data.min(), data.max())
    im = ax.imshow(data, origin="lower", extent=(0, edge, 0, edge), cmap=th.heat, vmin=lo, vmax=hi)
    _style(ax, th, f"Core die {die + 1} of {r.scenario.layers}: peak {data.max():.1f} °C",
           "x (mm)", "y (mm)", grid="")
    _colorbar(fig, im, ax, th, "Temperature (°C)")
    return im


def draw_profile(ax, r: Result, th: Theme):
    """Peak and mean temperature of each die."""
    y = np.arange(1, r.scenario.layers + 1)
    ax.plot(r.core_max, y, color=th.series[1], lw=2, marker="o", ms=5, label="Peak")
    ax.plot(r.core_mean, y, color=th.series[0], lw=2, marker="o", ms=5, label="Mean")
    lo = min(r.core_mean.min(), val("refresh_double_temp"), r.scenario.t_limit)
    hi = max(r.core_max.max(), 85.0, r.scenario.t_limit)
    ax.set_xlim(lo - 3, hi + 3)
    ax.set_ylim(0.3, r.scenario.layers + 1.4)
    top = r.scenario.layers + 0.7
    marks = [(val("refresh_double_temp"), "2x refresh", th.warning),
             (r.scenario.t_limit, "limit", th.critical)]
    for x, text, color in marks:
        ax.axvline(x, color=color, lw=1.2)
        ax.text(x - 0.4, top, text, color=th.ink2, fontsize=8, ha="right")
    _style(ax, th, "Temperature by die", "Temperature (°C)", "Core die (1 = at the base die)", "x")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    _legend(ax, th, loc="lower left")


def overview(fig: Figure, r: Result, th: Theme = DARK):
    _start(fig, th)
    a, b = fig.subplots(1, 2, width_ratios=(1.15, 1))
    draw_plan(fig, a, r, int(np.argmax(r.core_max)), th)
    draw_profile(b, r, th)
    fig.tight_layout(pad=1.6)


def thermal_maps(fig: Figure, r: Result, die: int, th: Theme = DARK):
    _start(fig, th)
    a, b = fig.subplots(1, 2, width_ratios=(1, 1.15))
    lo, hi = r.field[: r.core_cells[-1] + 1].min(), r.field.max()
    draw_plan(fig, a, r, die, th, (lo, hi))
    dz, _, _ = r.stack.z_cells()
    z = np.concatenate([[0], np.cumsum(dz)]) * 1e6
    x = np.linspace(0, r.stack.lx * 1e3, r.stack.nx + 1)
    # Cut through the hottest row, seen from the front.
    row = int(np.unravel_index(np.argmax(r.field[list(r.core_cells)]), (len(r.core_cells),
              r.stack.ny, r.stack.nx))[1])
    im = b.pcolormesh(x, z, r.field[:, row, :], cmap=th.heat, vmin=lo, vmax=hi)
    _style(b, th, "Cross-section through the hottest row", "x (mm)", "Height (µm, stretched)",
           grid="")
    mid = z[r.core_cells[die]] + dz[r.core_cells[die]] * 5e5
    b.annotate("◂", (1.004, mid), xycoords=("axes fraction", "data"), color=th.ink, va="center",
               fontsize=11)
    _colorbar(fig, im, b, th, "Temperature (°C)")
    fig.tight_layout(pad=1.6)


def bandwidth_figure(fig: Figure, r: Result, th: Theme = DARK):
    """Where the peak goes, and delivered bandwidth and temperature against offered load."""
    _start(fig, th)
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
    colors = [th.muted] * (len(rows) - 1) + [th.series[0]]
    a.barh(y, shown, height=0.55, color=colors)
    for yi, (_, v), w in zip(y, rows, shown, strict=True):
        a.text(w + bw.peak * 0.015, yi, f"{v:,.0f}" + (" (off scale)" if v > ceiling else ""),
               va="center", color=th.ink, fontsize=9)
    a.set_yticks(y, [n for n, _ in rows])
    a.set_xlim(0, bw.peak * 1.6)
    _style(a, th, f"Bandwidth budget (limited by {bw.limiter})", "GB/s", "", "x")
    loads = np.linspace(0.1, 1.0, 13)
    pts = [evaluate(replace(r.scenario, demand=float(d))) for d in loads]
    offered = loads * bw.peak
    b.plot(offered, offered, color=th.muted, lw=1.5, label="Offered")
    b.plot(offered, [p.bandwidth.delivered for p in pts], color=th.series[0], lw=2,
           label="Delivered")
    _style(b, th, "Delivered bandwidth", "", "GB/s")
    _legend(b, th, loc="lower right")
    c.plot(offered, [p.t_max for p in pts], color=th.series[1], lw=2)
    c.axhline(r.scenario.t_limit, color=th.critical, lw=1.2)
    c.text(offered[0], r.scenario.t_limit - 1, "limit", color=th.ink2, fontsize=8, va="top")
    _style(c, th, "Peak DRAM temperature", "Offered load (GB/s)", "°C")
    fig.tight_layout(pad=1.6)


def design_space(fig: Figure, data: dict[str, np.ndarray], rows, cols, peak: float,
                 th: Theme = DARK):
    """Sustainable bandwidth by cooling (rows) and stack height (columns), one panel per bond."""
    _start(fig, th)
    fig.set_layout_engine("constrained", w_pad=0.12, h_pad=0.12)
    axes = fig.subplots(1, len(data), sharey=True)
    for ax, (bond, values) in zip(np.atleast_1d(axes), data.items(), strict=True):
        im = ax.imshow(values, cmap=th.blues, vmin=0, vmax=peak, aspect="auto")
        for (i, j), v in np.ndenumerate(values):
            rgb = np.array(th.blues(v / peak)[:3])
            dark_text = rgb @ (0.299, 0.587, 0.114) > 0.55
            ax.text(j, i, f"{v:,.0f}\n{100 * v / peak:.0f}%", ha="center", va="center",
                    fontsize=9, color="#0b0b0b" if dark_text else "#ffffff")
        ax.set_xticks(range(len(cols)), [f"{c}-high" for c in cols])
        ax.set_yticks(range(len(rows)), rows)
        _style(ax, th, bond, "", "", grid="")
        ax.set_xticks(np.arange(1, len(cols)) - 0.5, minor=True)
        ax.set_yticks(np.arange(1, len(rows)) - 0.5, minor=True)
        ax.grid(which="minor", color=th.surface, linewidth=2)
        ax.tick_params(which="minor", length=0)
    _colorbar(fig, im, list(np.atleast_1d(axes)), th, "Sustainable GB/s per stack")


def comparison(fig: Figure, results: Sequence[Result], th: Theme = DARK):
    """Small multiples, one measure per panel, so no axis carries two scales."""
    _start(fig, th)
    axes = fig.subplots(1, 4, sharey=True)
    y = np.arange(len(results))[::-1]
    specs = [("Delivered (GB/s)", lambda r: r.bandwidth.delivered, "{:,.0f}"),
             ("Peak DRAM (°C)", lambda r: r.t_max, "{:.1f}"),
             ("Power (W)", lambda r: r.power_total, "{:.1f}"),
             ("Energy (pJ/bit)", lambda r: r.energy_per_bit, "{:.2f}")]
    for ax, (title, get, fmt) in zip(axes, specs, strict=True):
        v = [get(r) for r in results]
        ax.barh(y, np.nan_to_num(v), height=0.5, color=th.series[0])
        top = float(np.nan_to_num(v).max()) or 1.0  # an infeasible design delivers nothing
        for yi, vi in zip(y, v, strict=True):
            ax.text(np.nan_to_num(vi) + top * 0.03, yi,
                    "n/a" if np.isnan(vi) else fmt.format(vi), va="center", color=th.ink,
                    fontsize=9)
        ax.set_xlim(0, top * 1.4)
        ax.set_ylim(-0.7, len(results) - 0.3)
        _style(ax, th, title, "", "", "x")
        ax.set_yticks(y, [r.scenario.name for r in results])
    fig.tight_layout(pad=1.6)


def transient_figure(fig: Figure, tr: TransientResult, t_limit: float, th: Theme = DARK):
    _start(fig, th)
    a, b, c = fig.subplots(3, 1, sharex=True, height_ratios=(1.3, 1.3, 0.7))
    ms = tr.time * 1e3
    a.plot(ms, tr.t_max, color=th.series[1], lw=2)
    for temp, text, color in ((val("refresh_double_temp"), "2x refresh", th.warning),
                              (t_limit, "limit", th.critical)):
        a.axhline(temp, color=color, lw=1.2)
        a.annotate(text, (1.005, temp), xycoords=("axes fraction", "data"), color=th.ink2,
                   fontsize=8, va="center")
    a.set_ylim(None, max(tr.t_max.max(), t_limit) + 3)
    _style(a, th, "Peak DRAM temperature", "", "°C")
    b.plot(ms, tr.offered, color=th.muted, lw=1.5, label="Offered")
    b.plot(ms, tr.delivered, color=th.series[0], lw=2, label="Delivered")
    b.set_ylim(0, max(tr.offered.max(), 1.0) * 1.4)
    _style(b, th, "Bandwidth", "", "GB/s")
    _legend(b, th, loc="upper right", ncols=2)
    c.step(ms, tr.refresh, where="post", color=th.series[2], lw=2)
    c.set_ylim(0, max(4.4, tr.refresh.max() + 0.4))
    c.set_yticks([1, 2, 4], ["1x", "2x", "4x"])
    for ax in (a, b, c):
        ax.set_xlim(0, ms[-1])
    _style(c, th, "Refresh rate", "Time (ms)", "")
    fig.tight_layout(pad=1.6)


def sensitivity_figure(fig: Figure, rows, th: Theme = DARK, step: float = 0.2):
    _start(fig, th)
    ax = fig.subplots()
    y = np.arange(len(rows))[::-1]
    pct = f"{step:.0%}"
    ax.barh(y + 0.19, [r[1] for r in rows], height=0.34, color=th.series[0], label=f"Input -{pct}")
    ax.barh(y - 0.19, [r[2] for r in rows], height=0.34, color=th.series[1], label=f"Input +{pct}")
    ax.axvline(0, color=th.axis, lw=1)
    ax.set_yticks(y, [r[0] for r in rows])
    _style(ax, th, "Change in peak DRAM temperature at fixed load", "K", "", "x")
    _legend(ax, th, loc="lower right")
    fig.tight_layout(pad=1.6)


def compute_design_space(base: Scenario, heights, coolings, bonds) -> dict[str, np.ndarray]:
    """Sustainable bandwidth for each combination, using each cooling preset as published."""
    return {
        b: np.array([[evaluate(replace(base, layers=n, bond=b, cooling=c, cooling_r=None,
                                       coolant_c=None, demand=1.0)).bandwidth.delivered
                      for n in heights] for c in coolings])
        for b in bonds
    }
