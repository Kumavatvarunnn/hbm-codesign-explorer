"""Stack power from bandwidth, anchored to measured H200 (HBM3E) memory power.

Anchor: 248 W at 4.52 TB/s over six 8-high stacks, i.e. 6.86 pJ/bit including background.
That total is measured; how it splits between background, refresh, activation, data movement
and the base die is not, and rests on the shares listed in ``parameters.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .parameters import val

ANCHOR_STACKS = 6
ANCHOR_LAYERS = 8


@dataclass(frozen=True)
class EnergyModel:
    """Energies in pJ/bit, powers in W per core die."""

    data_pj: float
    activate_pj: float  # at the anchor's reads per activation
    background_w: float  # per core die, excluding refresh
    refresh_w: float  # per core die at 1x refresh

    @classmethod
    def from_anchor(cls) -> EnergyModel:
        stack_w = val("h200_power") / ANCHOR_STACKS
        bits = val("h200_bandwidth") * 1e12 * 8 / ANCHOR_STACKS
        background = stack_w * val("background_share")
        dynamic_pj = (stack_w - background) / bits * 1e12
        act = dynamic_pj * val("activation_share")
        refresh = background * val("refresh_share_of_background")
        return cls(
            data_pj=dynamic_pj - act,
            activate_pj=act,
            background_w=(background - refresh) / ANCHOR_LAYERS,
            refresh_w=refresh / ANCHOR_LAYERS,
        )


@dataclass(frozen=True)
class PowerMap:
    """Power by die. Index 0 of the arrays is the core die next to the base die."""

    base: float
    core_bank: np.ndarray
    core_tsv: np.ndarray
    refresh: float
    background: float
    activation: float
    data: float

    @property
    def total(self) -> float:
        return float(self.base + self.core_bank.sum() + self.core_tsv.sum())


def die_weights(layers: int, gradient: float) -> np.ndarray:
    """Share of accesses served by each die. +1 favours the top, -1 the bottom."""
    pos = np.linspace(-1.0, 1.0, layers)
    w = 1.0 + gradient * pos
    return w / w.sum()


def power_map(
    delivered_gbs: float,
    layers: int,
    reads_per_act: float,
    multiplier: float,
    gradient: float = 0.0,
    energy_scale: float = 1.0,
    model: EnergyModel | None = None,
) -> PowerMap:
    """Split stack power over dies, at the reference temperature."""
    em = model or EnergyModel.from_anchor()
    bits = delivered_gbs * 1e9 * 8
    data = bits * em.data_pj * 1e-12 * energy_scale
    act = bits * em.activate_pj * val("h200_reads_per_activate") / reads_per_act * 1e-12
    act *= energy_scale
    refresh_die = em.refresh_w * multiplier
    base = data * val("base_share_of_data")
    core = (data - base + act) * die_weights(layers, gradient)
    core = core + em.background_w + refresh_die
    tsv = core * val("tsv_share_of_core")
    return PowerMap(
        base=base,
        core_bank=core - tsv,
        core_tsv=tsv,
        refresh=refresh_die * layers,
        background=em.background_w * layers,
        activation=act,
        data=data,
    )
