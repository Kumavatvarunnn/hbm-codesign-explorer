"""Millisecond-scale transient with a refresh and throttling controller."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import dctn, idctn

from .bandwidth import bandwidth
from .model import Scenario, build_stack, refresh_bands, source_shapes
from .parameters import WORKLOADS, val
from .power import power_map
from .thermal import ModalSolver


@dataclass(frozen=True)
class TransientResult:
    """Time series; time in s, bandwidth in GB/s, power in W."""

    time: np.ndarray
    t_max: np.ndarray
    offered: np.ndarray
    delivered: np.ndarray
    power: np.ndarray
    refresh: np.ndarray


def simulate(
    s: Scenario,
    duration: float = 1.0,
    dt: float = 2e-3,
    burst_period: float = 0.4,
    burst_duty: float = 0.6,
    idle_demand: float = 0.1,
    hysteresis: float = 2.0,
) -> TransientResult:
    """Square-wave load between ``s.demand`` and ``idle_demand``, starting at the sink temperature.

    The controller samples peak DRAM temperature once per step. It raises refresh as soon as a
    band is exceeded and lowers it only ``hysteresis`` K below the threshold. Above the limit it
    cuts load by 10% per step; below the limit less hysteresis it restores 5% per step.
    The sink resistance is constant, so cold-plate and coolant heat-up are not represented.
    """
    if dt <= 0 or duration < dt:
        raise ValueError("need 0 < dt <= duration")
    stack = build_stack(s)
    solver = ModalSolver(stack, dt)
    n = s.layers
    tsv, bank = source_shapes(s.grid, s.hotspot)
    to_modes = lambda a: dctn(a, axes=(-2, -1), norm="ortho")  # noqa: E731
    tsv_m, bank_m = to_modes(tsv), to_modes(bank)
    base_m = 0.5 * tsv_m + to_modes(np.full_like(tsv, 0.5 / s.grid**2))
    cores = [stack.layer_slice(f"core{i}").start for i in range(n)]
    dies = [stack.layer_slice("base").start, *cores]
    boundary = to_modes(np.broadcast_to(solver.boundary[:, None, None],
                                        (solver.nz, s.grid, s.grid)))
    state = to_modes(np.full((solver.nz, s.grid, s.grid), stack.t_top))
    cap = solver.capacity[:, None, None]
    steps = int(round(duration / dt))
    out = np.zeros((6, steps + 1))
    mult, throttle, peak = 1.0, 1.0, stack.t_top
    mean = np.full(n + 1, stack.t_top)
    bands = refresh_bands(s.t_limit)
    reads, beta, tref = WORKLOADS[s.workload], val("power_temp_coeff"), val("power_ref_temp")
    out[:, 0] = (0.0, peak, 0.0, 0.0, 0.0, mult)
    for step in range(1, steps + 1):
        now = step * dt
        load = s.demand if (now % burst_period) < burst_duty * burst_period else idle_demand
        for m, top in bands[:-1]:
            nxt = bands[[b[0] for b in bands].index(m) + 1][0]
            if peak > top:
                mult = max(mult, nxt)
            elif peak < top - hysteresis:
                mult = min(mult, m)
        if peak > s.t_limit:
            throttle = max(0.05, throttle * 0.9)
        elif peak < s.t_limit - hysteresis:
            throttle = min(1.0, throttle * 1.05)
        bw = bandwidth(s.generation, n, s.rate_gbps, load * throttle, reads, mult,
                       s.per_bank_refresh, s.scheduling)
        pm = power_map(bw.delivered, n, reads, mult, s.die_gradient, s.energy_scale)
        scale = 1.0 + beta * (mean - tref)
        rhs = boundary + cap * state
        rhs[dies[0]] += pm.base * scale[0] * base_m / stack.cell_area
        for i, c in enumerate(cores):
            rhs[c] += (
                (pm.core_bank[i] * bank_m + pm.core_tsv[i] * tsv_m) * scale[i + 1]
                / stack.cell_area
            )
        state = solver.solve_modes(rhs)
        temps = idctn(state[dies], axes=(1, 2), norm="ortho")
        mean = temps.mean(axis=(1, 2))
        peak = float(temps[1:].max())
        total = pm.base * scale[0] + float(((pm.core_bank + pm.core_tsv) * scale[1:]).sum())
        out[:, step] = (now, peak, bw.peak * load, bw.delivered, total, mult)
    return TransientResult(*out)
