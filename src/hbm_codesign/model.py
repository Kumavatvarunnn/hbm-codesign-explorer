"""Scenario definition and the coupled thermal / power / refresh / bandwidth evaluation."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields, replace
from functools import lru_cache

import numpy as np
from scipy.fft import dctn, idctn

from .bandwidth import BandwidthResult, bandwidth
from .parameters import (
    BONDS,
    COOLING,
    CORE_DIE_UM,
    GENERATIONS,
    PARAMS,
    STACK_HEIGHTS,
    WORKLOADS,
    val,
)
from .power import PowerMap, power_map
from .thermal import Layer, ModalSolver, Stack

MM2 = 1e-6  # mm2K/W -> m2K/W


@dataclass(frozen=True)
class Scenario:
    """One design point. Defaults are the 12-high HBM3E reference case."""

    name: str = "HBM3E 12-high"
    generation: str = "HBM3E"
    layers: int = 12
    rate_gbps: float = 9.2
    bond: str = "Micro-bump"
    cooling: str = "Cold plate"
    cooling_r: float | None = None  # mm2K/W, overrides the preset
    coolant_c: float | None = None  # C, overrides the preset
    gpu_crosstalk: float = 10.0  # K added to the sink by the neighbouring processor
    demand: float = 0.8  # offered load as a share of peak
    workload: str = "AI training mix"
    per_bank_refresh: bool = True
    scheduling: float = 0.95
    die_gradient: float = 0.0
    hotspot: float = 1.0  # power density of the busy bank quadrant relative to the others
    energy_scale: float = 1.0
    t_limit: float = 95.0
    grid: int = 32

    def __post_init__(self) -> None:
        checks = {
            "generation": self.generation in GENERATIONS,
            "layers": self.layers in STACK_HEIGHTS,
            "bond": self.bond in BONDS,
            "cooling": self.cooling in COOLING,
            "workload": self.workload in WORKLOADS,
            "rate_gbps": self.rate_gbps > 0,
            "cooling_r": self.cooling_r is None or self.cooling_r > 0,
            "demand": 0.0 <= self.demand <= 1.0,
            "scheduling": 0.0 < self.scheduling <= 1.0,
            "die_gradient": -1.0 <= self.die_gradient <= 1.0,
            "hotspot": self.hotspot >= 1.0,
            "energy_scale": self.energy_scale > 0,
            "grid": self.grid >= 8,
        }
        bad = [k for k, ok in checks.items() if not ok]
        if bad:
            raise ValueError(f"invalid scenario field(s): {', '.join(bad)}")

    @property
    def sink_r(self) -> float:
        return self.cooling_r if self.cooling_r is not None else COOLING[self.cooling][0]

    @property
    def sink_temp(self) -> float:
        base = self.coolant_c if self.coolant_c is not None else COOLING[self.cooling][1]
        return base + self.gpu_crosstalk

    @property
    def capacity_gb(self) -> float:
        return GENERATIONS[self.generation].die_gbit * self.layers / 8

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Scenario:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown scenario field(s): {', '.join(sorted(unknown))}")
        return cls(**data)


def build_stack(s: Scenario) -> Stack:
    """Base die, then (bond, core die) x N, then TIM. The top die fills the package height."""
    um = 1e-6
    k_si, cv_si = val("k_silicon"), val("cv_silicon")
    bond_um, bond_r = BONDS[s.bond]
    r_joint = (bond_r + val("r_beol")) * MM2
    core_um = CORE_DIE_UM[s.layers]
    used = val("base_die_thickness") + s.layers * bond_um + (s.layers - 1) * core_um
    top_um = max(core_um, GENERATIONS[s.generation].height_um - used)
    layers = [Layer("base", val("base_die_thickness") * um, k_si, cv_si)]
    for i in range(s.layers):
        layers.append(Layer(f"bond{i}", bond_um * um, bond_um * um / r_joint, val("cv_bond")))
        t = top_um if i == s.layers - 1 else core_um
        layers.append(Layer(f"core{i}", t * um, k_si, cv_si))
    layers.append(Layer("tim", val("tim_thickness") * um, val("k_tim"), val("cv_tim")))
    edge = val("die_edge") * 1e-3
    return Stack(
        tuple(layers), edge, edge, s.grid, s.grid, h_top=1.0 / (s.sink_r * MM2), t_top=s.sink_temp
    )


def source_shapes(grid: int, hotspot: float) -> tuple[np.ndarray, np.ndarray]:
    """Unit-sum lateral power maps: (TSV strip, banks)."""
    edges = np.linspace(0.0, 1.0, grid + 1)
    half = val("tsv_strip_fraction") / 2
    overlap = np.minimum(edges[1:], 0.5 + half) - np.maximum(edges[:-1], 0.5 - half)
    strip = np.clip(overlap, 0.0, None) * grid  # exact cell coverage, so any grid works
    tsv = np.repeat(strip[:, None], grid, axis=1)
    bank = 1.0 - tsv
    q = grid // 2
    weight = np.ones((grid, grid))
    weight[q:, q:] = hotspot
    bank = bank * weight
    return tsv / tsv.sum(), bank / bank.sum()


@dataclass(frozen=True)
class Response:
    """Linear map from the 2N+1 source powers to the temperature field."""

    stack: Stack
    ambient: float
    unit_fields: np.ndarray  # (nz, ny, nx, sources), K/W
    die_mean: np.ndarray  # (N+1 dies, sources), K/W
    core_cells: tuple[int, ...]
    base_cell: int


@lru_cache(maxsize=64)
def _response(key: Scenario) -> Response:
    stack = build_stack(key)
    solver = ModalSolver(stack)
    n = key.layers
    tsv, bank = source_shapes(key.grid, key.hotspot)
    base_cell = stack.layer_slice("base").start
    cores = tuple(stack.layer_slice(f"core{i}").start for i in range(n))
    # Source order: base, bank 0..N-1, TSV 0..N-1.
    flux = np.zeros((solver.nz, key.grid, key.grid, 2 * n + 1))
    flux[base_cell, :, :, 0] = 0.5 * tsv + 0.5 / key.grid**2
    for i, c in enumerate(cores):
        flux[c, :, :, 1 + i] = bank
        flux[c, :, :, 1 + n + i] = tsv
    flux /= stack.cell_area
    modes = solver.solve_modes(dctn(flux, axes=(1, 2), norm="ortho"))
    unit = idctn(modes, axes=(1, 2), norm="ortho")
    dies = [base_cell, *cores]
    mean = np.stack([unit[c].mean(axis=(0, 1)) for c in dies])
    return Response(stack, stack.t_top, unit, mean, cores, base_cell)


def response(s: Scenario) -> Response:
    """Thermal response, cached on the fields that change the thermal problem."""
    return _response(
        Scenario(
            name="", generation=s.generation, layers=s.layers, bond=s.bond, grid=s.grid,
            cooling_r=s.sink_r, coolant_c=s.sink_temp, gpu_crosstalk=0.0, hotspot=s.hotspot,
        )
    )


class ThermalRunaway(RuntimeError):
    """Power grows with temperature faster than the package can remove it."""


def solve_coupled(resp: Response, pmap: PowerMap) -> tuple[np.ndarray, np.ndarray]:
    """Temperature field and source powers, with power rising linearly in die temperature.

    p = p0 (1 + b (Tdie - Tref)) and Tdie = Tamb + R p give one small linear system.
    """
    p0 = np.concatenate([[pmap.base], pmap.core_bank, pmap.core_tsv])
    n = len(pmap.core_bank)
    b = val("power_temp_coeff")
    die_of = np.concatenate([[0], np.arange(1, n + 1), np.arange(1, n + 1)])
    gain = b * p0[:, None] * resp.die_mean[die_of]
    if np.max(np.abs(np.linalg.eigvals(gain))) >= 1.0:
        raise ThermalRunaway("no steady state: power-temperature loop gain is at least 1")
    rhs = p0 * (1.0 + b * (resp.ambient - val("power_ref_temp")))
    p = np.linalg.solve(np.eye(len(p0)) - gain, rhs)
    return resp.ambient + resp.unit_fields @ p, p


@dataclass(frozen=True)
class Result:
    """Everything the GUI and CLI report about one scenario."""

    scenario: Scenario
    bandwidth: BandwidthResult
    power: PowerMap
    power_total: float
    refresh_multiplier: float
    throttled: bool
    feasible: bool
    field: np.ndarray
    core_max: np.ndarray
    core_mean: np.ndarray
    base_max: float
    t_max: float
    t_unthrottled: float
    stack: Stack
    core_cells: tuple[int, ...]

    @property
    def energy_per_bit(self) -> float:
        """pJ/bit, all power included."""
        if self.bandwidth.delivered <= 0:
            return float("nan")
        return self.power_total / (self.bandwidth.delivered * 8e9) * 1e12

    @property
    def headroom(self) -> float:
        return self.scenario.t_limit - self.t_max

    @property
    def theta(self) -> float:
        """Peak-to-sink thermal resistance in K/W."""
        return (self.t_max - self.stack.t_top) / self.power_total


def refresh_bands(t_limit: float) -> list[tuple[float, float]]:
    """(refresh multiplier, hottest temperature allowed at it), up to the design limit."""
    knots = [(1.0, val("refresh_double_temp")), (2.0, val("refresh_quad_temp")), (4.0, np.inf)]
    bands: list[tuple[float, float]] = []
    for mult, top in knots:
        bands.append((mult, min(top, t_limit)))
        if t_limit <= top:
            break
    return bands


def _point(s: Scenario, resp: Response, demand: float, mult: float):
    reads = WORKLOADS[s.workload]
    bw = bandwidth(s.generation, s.layers, s.rate_gbps, demand, reads, mult,
                   s.per_bank_refresh, s.scheduling)
    pm = power_map(bw.delivered, s.layers, reads, mult, s.die_gradient, s.energy_scale)
    field, p = solve_coupled(resp, pm)
    return bw, pm, field, p


def _core_peak(resp: Response, field: np.ndarray) -> float:
    return float(field[list(resp.core_cells)].max())


def evaluate(s: Scenario) -> Result:
    """Steady operating point.

    The controller uses the slowest refresh rate whose temperature band contains the resulting
    peak DRAM temperature. If none does, the offered load is cut until one does, and the band
    giving the most bandwidth wins. Choosing bands this way avoids the endless oscillation of
    iterating between "cool, so refresh slowly" and "hot, so refresh fast".
    """
    resp = response(s)
    bands = refresh_bands(s.t_limit)
    chosen = None
    t_unthrottled = float("nan")
    for mult, top in bands:
        point = _point(s, resp, s.demand, mult)
        t_unthrottled = _core_peak(resp, point[2])
        if t_unthrottled <= top:
            chosen = (mult, point)
            break
    throttled = chosen is None
    feasible = True
    if chosen is None:
        best = -1.0
        for mult, top in bands:
            if _core_peak(resp, _point(s, resp, 0.0, mult)[2]) > top:
                continue
            lo, hi = 0.0, s.demand
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if _core_peak(resp, _point(s, resp, mid, mult)[2]) <= top:
                    lo = mid
                else:
                    hi = mid
            point = _point(s, resp, lo, mult)
            if point[0].delivered > best:
                best = point[0].delivered
                chosen = (mult, point)
        if chosen is None:  # too hot even when idle
            feasible = False
            chosen = (bands[-1][0], _point(s, resp, 0.0, bands[-1][0]))
    mult, (bw, pm, field, p) = chosen
    cores = field[list(resp.core_cells)]
    return Result(
        scenario=s,
        bandwidth=replace(bw, offered=bw.peak * s.demand,
                          limiter="temperature" if throttled else bw.limiter),
        power=pm,
        power_total=float(p.sum()),
        refresh_multiplier=mult,
        throttled=throttled,
        feasible=feasible,
        field=field,
        core_max=cores.max(axis=(1, 2)),
        core_mean=cores.mean(axis=(1, 2)),
        base_max=float(field[resp.base_cell].max()),
        t_max=float(cores.max()),
        t_unthrottled=t_unthrottled,
        stack=resp.stack,
        core_cells=resp.core_cells,
    )


def sustainable_bandwidth(s: Scenario) -> Result:
    """Most bandwidth the design can hold indefinitely within its temperature limit."""
    return evaluate(replace(s, demand=1.0))


def sweep(base: Scenario, field_name: str, values: Iterable) -> list[Result]:
    """Evaluate ``base`` with one field replaced by each value."""
    return [evaluate(replace(base, **{field_name: v})) for v in values]


@contextmanager
def perturbed(values: Mapping[str, float] | None = None,
              factors: Mapping[str, float] | None = None,
              bond_factor: float = 1.0) -> Iterator[None]:
    """Temporarily set (``values``) or scale (``factors``) model parameters and bond resistance."""
    params, bonds = dict(PARAMS), dict(BONDS)
    try:
        for key, v in (values or {}).items():
            PARAMS[key] = replace(PARAMS[key], value=v)
        for key, f in (factors or {}).items():
            PARAMS[key] = replace(PARAMS[key], value=PARAMS[key].value * f)
        for key, (thickness, r) in bonds.items():
            BONDS[key] = (thickness, r * bond_factor)
        _response.cache_clear()  # responses are cached by scenario, which these do not appear in
        yield
    finally:
        PARAMS.update(params)
        BONDS.update(bonds)
        _response.cache_clear()


def sensitivity(base: Scenario, step: float = 0.2) -> list[tuple[str, float, float]]:
    """Peak-temperature change (K) for -step and +step on each main thermal/power input.

    Refresh rate and load are held at the base operating point, so this shows the thermal model
    alone, not controller jumps. Returned largest effect first.
    """
    ref = evaluate(base)
    mult, reads = ref.refresh_multiplier, WORKLOADS[base.workload]

    def peak(s: Scenario) -> float:
        pm = power_map(ref.bandwidth.delivered, s.layers, reads, mult, s.die_gradient,
                       s.energy_scale)
        resp = response(s)
        return _core_peak(resp, solve_coupled(resp, pm)[0])

    def with_factor(key: str, f: float) -> float:
        with perturbed(factors={key: f}):
            return peak(base)

    def with_bond(f: float) -> float:
        with perturbed(bond_factor=f):
            return peak(base)

    cases = {
        "Energy per bit": lambda f: peak(replace(base, energy_scale=base.energy_scale * f)),
        "Cooling resistance": lambda f: peak(replace(base, cooling_r=base.sink_r * f)),
        "Bond resistance": with_bond,
    }
    for key, label in {
        "r_beol": "BEOL resistance", "k_silicon": "Silicon conductivity",
        "k_tim": "TIM conductivity", "base_share_of_data": "Base-die share of data power",
        "tsv_share_of_core": "TSV share of core power",
        "background_share": "Background share of power",
        "power_temp_coeff": "Power-temperature slope",
    }.items():
        cases[label] = lambda f, key=key: with_factor(key, f)
    t0 = peak(base)
    rows = [(label, run(1 - step) - t0, run(1 + step) - t0) for label, run in cases.items()]
    return sorted(rows, key=lambda r: -max(abs(r[1]), abs(r[2])))
