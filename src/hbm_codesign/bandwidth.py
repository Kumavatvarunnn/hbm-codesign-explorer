"""Bandwidth of one stack: interface peak, then what refresh and row activations leave."""

from __future__ import annotations

from dataclasses import dataclass

from .parameters import GENERATIONS, val

BYTES_PER_READ = 32  # 32-bit pseudo-channel x burst length 8
BANKS_PER_SID = 16  # per pseudo-channel and per group of four dies


@dataclass(frozen=True)
class BandwidthResult:
    """All values in GB/s."""

    peak: float
    after_refresh: float
    after_scheduling: float
    activation_ceiling: float
    offered: float
    delivered: float
    limiter: str

    @property
    def efficiency(self) -> float:
        return self.delivered / self.peak


def peak_bandwidth(width_bits: int, rate_gbps: float) -> float:
    """Interface bandwidth in GB/s."""
    return width_bits * rate_gbps / 8.0


def refresh_loss(trfc_ns: float, multiplier: float, per_bank: bool) -> float:
    """Share of data-bus time lost to refresh.

    All-bank refresh idles the whole pseudo-channel for tRFC in every tREFI. Per-bank refresh
    leaves the bus usable; its cost appears in :func:`activation_ceiling`.
    """
    return 0.0 if per_bank else min(1.0, trfc_ns * multiplier / val("trefi"))


def activation_ceiling(
    generation: str, layers: int, reads_per_act: float, multiplier: float, per_bank: bool
) -> float:
    """GB/s sustainable given tFAW, tRC and the banks taken by refresh."""
    gen = GENERATIONS[generation]
    banks = BANKS_PER_SID * max(1, layers // 4)
    trefi = val("trefi") / multiplier
    faw_rate = 4.0 / val("tfaw")  # activations per ns per pseudo-channel
    bank_rate = banks / val("trc")
    if per_bank:
        faw_rate -= banks / trefi  # REFpb commands share the four-activate window
        bank_rate *= max(0.0, 1.0 - gen.trfcpb_ns / trefi)
        scale = 1.0
    else:
        scale = max(0.0, 1.0 - gen.trfc_ns[layers] / trefi)
    rate = max(0.0, min(faw_rate, bank_rate)) * scale
    return gen.pseudo_channels * rate * reads_per_act * BYTES_PER_READ


def bandwidth(
    generation: str,
    layers: int,
    rate_gbps: float,
    demand: float,
    reads_per_act: float,
    multiplier: float = 1.0,
    per_bank: bool = True,
    scheduling: float = 0.95,
) -> BandwidthResult:
    """Delivered bandwidth for an offered load ``demand`` (share of peak)."""
    gen = GENERATIONS[generation]
    peak = peak_bandwidth(gen.width_bits, rate_gbps)
    after_refresh = peak * (1.0 - refresh_loss(gen.trfc_ns[layers], multiplier, per_bank))
    after_sched = after_refresh * scheduling
    act = activation_ceiling(generation, layers, reads_per_act, multiplier, per_bank)
    offered = peak * demand
    options = {"demand": offered, "data bus": after_sched, "row activation": act}
    limiter = min(options, key=options.__getitem__)
    return BandwidthResult(
        peak, after_refresh, after_sched, act, offered, options[limiter], limiter
    )
