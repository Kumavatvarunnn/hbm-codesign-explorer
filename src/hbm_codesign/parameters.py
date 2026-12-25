"""Every number the model uses, with its origin.

``kind`` is one of:

* ``spec``       - from a JEDEC standard (directly, or as transcribed by an open tool)
* ``published``  - measured or simulated by someone else, in a citable source
* ``derived``    - computed here from spec/published numbers
* ``assumption`` - chosen by the author; no source fixes it
"""

from __future__ import annotations

from dataclasses import dataclass

SOURCES: dict[str, str] = {
    "JESD238": "JEDEC JESD238 (HBM3), Jan 2022 press release; timing via Ramulator 2 hbm3.py",
    "JESD270-4": "JEDEC JESD270-4 (HBM4), Apr 2025 press release; timing via Ramulator 2 hbm4.py",
    "Ramulator2": "CMU-SAFARI/ramulator2 presets, commit 7bead6c (some values are its estimates)",
    "Micron-HBM3E": "Micron HBM3E product page (>9.2 Gb/s, 24 GB 8-high / 36 GB 12-high)",
    "Olgun2026": "Olgun et al., Understanding the Power Consumption of Modern HBM, "
    "arXiv:2610.14244",
    "OConnor2017": "O'Connor et al., Fine-Grained DRAM, MICRO 2017",
    "Song2025": "Song & Yoon, JSTS 25(2):142-147, 2025, doi:10.5573/JSTS.2025.25.2.142",
    "MDPI2025": "Thermal Issues Related to Hybrid Bonding of 3D-Stacked HBM: A Comprehensive "
    "Review, Electronics 14(13):2682, 2025 (reporting Oprins et al.)",
    "Bhati2016": "Bhati et al., DRAM Refresh Mechanisms, Penalties, and Trade-Offs, "
    "IEEE Trans. Computers 65(1), 2016",
    "HeightReports": "JEDEC package heights as reported by SemiAnalysis (720 um) and "
    "TrendForce (775 um, HBM4)",
    "Author": "Assumption made for this project",
}


@dataclass(frozen=True)
class Param:
    """A number plus where it came from."""

    name: str
    value: float
    unit: str
    kind: str
    source: str
    note: str = ""


_P = [
    # --- geometry -------------------------------------------------------------------
    Param("die_edge", 11.0, "mm", "published", "Song2025", "square footprint, base die the same"),
    Param("base_die_thickness", 60.0, "um", "assumption", "Author"),
    Param("ubump_standoff", 13.0, "um", "published", "MDPI2025"),
    Param("hybrid_bond_thickness", 1.3, "um", "published", "MDPI2025"),
    Param("tim_thickness", 50.0, "um", "published", "Song2025"),
    Param("tsv_strip_fraction", 0.12, "-", "assumption", "Author", "central strip, share of die"),
    # --- materials ------------------------------------------------------------------
    Param("k_silicon", 120.0, "W/m/K", "derived", "Author", "148 W/m/K x (300/353)^1.3, ~80 C"),
    Param("k_tim", 2.0, "W/m/K", "published", "Song2025"),
    Param("r_ubump", 4.2, "mm2K/W", "published", "MDPI2025", "measured, 40 um pitch"),
    Param("r_hybrid", 1.2, "mm2K/W", "published", "MDPI2025", "measured, W2W Cu/dielectric"),
    Param("r_beol", 1.5, "mm2K/W", "assumption", "Author", "~3 um DRAM BEOL at ~2 W/m/K"),
    Param("cv_silicon", 1.66e6, "J/m3/K", "published", "Author", "textbook value"),
    Param("cv_bond", 2.0e6, "J/m3/K", "assumption", "Author"),
    Param("cv_tim", 2.0e6, "J/m3/K", "assumption", "Author"),
    # --- power ----------------------------------------------------------------------
    Param("h200_power", 248.0, "W", "published", "Olgun2026", "6 stacks, measured under reads"),
    Param("h200_bandwidth", 4.52, "TB/s", "published", "Olgun2026", "measured, 6 stacks"),
    Param("h200_reads_per_activate", 4.0, "-", "published", "Olgun2026", "their modelled trace"),
    Param("activation_share", 1.21 / 3.92, "-", "published", "OConnor2017", "HBM2, 1.21/3.92"),
    Param("background_share", 0.15, "-", "assumption", "Author", "of power at the H200 anchor"),
    Param("refresh_share_of_background", 0.30, "-", "assumption", "Author", "at 1x refresh"),
    Param("base_share_of_data", 0.35, "-", "assumption", "Author", "PHY and routing in base die"),
    Param("tsv_share_of_core", 0.25, "-", "published", "Song2025", "0.5 W of 2 W per core die"),
    Param("power_temp_coeff", 0.039 / 38.0, "1/K", "derived", "Olgun2026", "IDD4R +3.9%, 48-86 C"),
    Param("power_ref_temp", 60.0, "C", "assumption", "Author", "temperature of the H200 anchor"),
    # --- refresh --------------------------------------------------------------------
    Param("trefi", 3900.0, "ns", "spec", "JESD238"),
    Param("refresh_double_temp", 85.0, "C", "published", "Bhati2016", "JEDEC DDRx extended range"),
    Param("refresh_quad_temp", 95.0, "C", "assumption", "Author", "4x above the JEDEC range"),
    Param("trc", 45.0, "ns", "published", "Ramulator2", "simulator estimate, not JEDEC"),
    Param("tfaw", 15.0, "ns", "published", "Ramulator2", "simulator estimate, not JEDEC"),
]

PARAMS: dict[str, Param] = {p.name: p for p in _P}


def val(name: str) -> float:
    """Value of a named parameter in its listed unit."""
    return PARAMS[name].value


@dataclass(frozen=True)
class Generation:
    """Interface-level description of one HBM generation."""

    name: str
    width_bits: int
    rate_gbps: float
    max_rate_gbps: float
    pseudo_channels: int
    die_gbit: int
    height_um: float
    trfc_ns: dict[int, float]
    trfcpb_ns: float
    note: str


GENERATIONS: dict[str, Generation] = {
    "HBM3": Generation(
        "HBM3", 1024, 6.4, 6.4, 32, 16, 720.0,
        {4: 260.0, 8: 350.0, 12: 410.0, 16: 450.0}, 200.0,
        "JESD238: 1024 bits at 6.4 Gb/s, 16 channels, 16 Gb dies",
    ),
    "HBM3E": Generation(
        "HBM3E", 1024, 9.2, 9.6, 32, 24, 720.0,
        {4: 360.0, 8: 410.0, 12: 450.0, 16: 490.0}, 240.0,
        "Vendor rate. tRFC for 24 Gb dies is borrowed from HBM4 (assumption)",
    ),
    "HBM4": Generation(
        "HBM4", 2048, 8.0, 8.0, 64, 32, 775.0,
        {4: 400.0, 8: 450.0, 12: 490.0, 16: 530.0}, 280.0,
        "JESD270-4: 2048 bits at 8 Gb/s, 32 channels, 32 Gb dies",
    ),
}

STACK_HEIGHTS = (4, 8, 12, 16)

#: Thinned core-die thickness by stack height (um). Assumption within the published 30-50 um range.
CORE_DIE_UM = {4: 50.0, 8: 50.0, 12: 35.0, 16: 30.0}

#: Bond technologies: (thickness um, thermal resistance mm2K/W)
BONDS: dict[str, tuple[float, float]] = {
    "Micro-bump": (val("ubump_standoff"), val("r_ubump")),
    "Hybrid bond": (val("hybrid_bond_thickness"), val("r_hybrid")),
}

#: Cooling presets: (area resistance above the TIM in mm2K/W, coolant/ambient C).
#: Air is the value (87.8) fitted to Song2025 (see benchmarks.py); the other two are assumptions.
COOLING: dict[str, tuple[float, float]] = {
    "Air heatsink": (88.0, 45.0),
    "Cold plate": (35.0, 35.0),
    "Advanced liquid": (15.0, 30.0),
}

#: Workload presets: reads per row activation. Assumptions chosen to span locality.
WORKLOADS: dict[str, float] = {
    "Streaming": 16.0,
    "AI training mix": 8.0,
    "Poor locality": 2.0,
    "Random access": 1.0,
}
