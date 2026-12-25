"""How far the answer moves when the uncertain inputs move together.

Each input is drawn from a uniform range by Latin hypercube sampling. Both bond types see the same
draws, so their difference is not blurred by the inputs they share.

The ranges are engineering judgement, not measured distributions. The study covers the inputs only:
it cannot see the error of treating each joint layer as laterally uniform (docs/validation.md).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from .model import Scenario, ThermalRunaway, evaluate, perturbed
from .parameters import BONDS


@dataclass(frozen=True)
class Spread:
    label: str
    key: str
    low: float
    high: float
    kind: str  # "scenario factor", "scenario offset", "parameter", "parameter factor" or "bond"
    why: str


SPREADS = (
    Spread("Energy per bit", "energy_scale", 0.8, 1.2, "scenario factor",
           "one device measured; other vendors and generations will differ"),
    Spread("Cooling resistance", "cooling_r", 0.8, 1.2, "scenario factor", "presets are assumed"),
    Spread("Heating by processor (K)", "gpu_crosstalk", -5.0, 5.0, "scenario offset",
           "depends on package layout"),
    Spread("Bond resistance", "bond", 0.75, 1.25, "bond", "pitch and underfill vary"),
    Spread("BEOL resistance (mm2K/W)", "r_beol", 0.75, 2.25, "parameter", "assumed"),
    Spread("Silicon conductivity", "k_silicon", 0.9, 1.1, "parameter factor",
           "doping and temperature"),
    Spread("TIM conductivity", "k_tim", 0.75, 1.25, "parameter factor", "material choice"),
    Spread("TSV strip width", "tsv_strip_fraction", 0.05, 0.40, "parameter",
           "same span as the refits in docs/validation.md"),
    Spread("TSV share of core power", "tsv_share_of_core", 0.15, 0.35, "parameter",
           "one published split"),
    Spread("Base-die share of data power", "base_share_of_data", 0.20, 0.50, "parameter",
           "assumed"),
    Spread("Background share of power", "background_share", 0.10, 0.25, "parameter", "assumed"),
)


@dataclass(frozen=True)
class Study:
    scenario: Scenario
    inputs: np.ndarray  # (samples, len(SPREADS))
    bandwidth: dict[str, np.ndarray]  # bond -> sustainable GB/s for each sample

    def percentiles(self, bond: str, q=(5, 50, 95)) -> np.ndarray:
        return np.percentile(self.bandwidth[bond], q)

    @property
    def hybrid_gain(self) -> np.ndarray:
        """Hybrid over micro-bump, minus one, sample by sample."""
        bump = self.bandwidth["Micro-bump"]
        ok = bump > 0
        return self.bandwidth["Hybrid bond"][ok] / bump[ok] - 1.0


def latin_hypercube(samples: int, dims: int, seed: int) -> np.ndarray:
    """Points in the unit cube with exactly one per ``1/samples`` slice of every axis."""
    rng = np.random.default_rng(seed)
    strata = np.stack([rng.permutation(samples) for _ in range(dims)], axis=1)
    return (strata + rng.random((samples, dims))) / samples


def _sustainable(s: Scenario) -> float:
    try:
        return evaluate(s).bandwidth.delivered
    except ThermalRunaway:
        return 0.0


def study(base: Scenario, samples: int = 200, seed: int = 1, grid: int = 16,
          progress: Callable[[int], bool] | None = None) -> Study | None:
    """Sustainable bandwidth of ``base`` with each bond type over the sampled inputs.

    ``progress`` is called with the number of finished samples; returning False cancels.
    """
    low = np.array([s.low for s in SPREADS])
    high = np.array([s.high for s in SPREADS])
    inputs = low + (high - low) * latin_hypercube(samples, len(SPREADS), seed)
    out = {bond: np.zeros(samples) for bond in BONDS}
    for i, row in enumerate(inputs):
        fields = {"demand": 1.0, "grid": grid}
        factors: dict[str, float] = {}
        values: dict[str, float] = {}
        bond_factor = 1.0
        nominal = {"energy_scale": base.energy_scale, "cooling_r": base.sink_r,
                   "gpu_crosstalk": base.gpu_crosstalk}
        for spread, x in zip(SPREADS, row, strict=True):
            if spread.kind == "scenario factor":
                fields[spread.key] = nominal[spread.key] * x
            elif spread.kind == "scenario offset":
                fields[spread.key] = max(0.0, nominal[spread.key] + x)
            elif spread.kind == "parameter":
                values[spread.key] = float(x)
            elif spread.kind == "parameter factor":
                factors[spread.key] = float(x)
            else:
                bond_factor = float(x)
        with perturbed(values, factors, bond_factor):
            for bond in BONDS:
                out[bond][i] = _sustainable(replace(base, bond=bond, **fields))
        if progress is not None and not progress(i + 1):
            return None
    return Study(base, inputs, out)
