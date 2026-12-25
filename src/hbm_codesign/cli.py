"""Command line: evaluate a scenario, or run the validation checks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .benchmarks import SONG2025, compare_song, slab_error, spreading_error
from .model import Result, Scenario, evaluate
from .parameters import BONDS, COOLING, GENERATIONS, STACK_HEIGHTS, WORKLOADS
from .uncertainty import Study, study


def report(r: Result) -> str:
    bw = r.bandwidth
    state = "infeasible" if not r.feasible else "throttled" if r.throttled else "ok"
    lines = [
        f"{r.scenario.name}: {state}",
        f"  bandwidth    {bw.delivered:8.0f} GB/s  ({bw.efficiency:.0%} of {bw.peak:.0f}; "
        f"limited by {bw.limiter})",
        f"  peak DRAM    {r.t_max:8.1f} C     (limit {r.scenario.t_limit:.0f} C)",
        f"  power        {r.power_total:8.1f} W     ({r.energy_per_bit:.2f} pJ/bit)",
        f"  refresh      {r.refresh_multiplier:8.0f} x",
    ]
    return "\n".join(lines)


def report_study(st: Study) -> str:
    lines = [f"{len(st.inputs)} samples of the uncertain inputs, full load",
             "  sustainable GB/s       5%   median      95%"]
    for bond in st.bandwidth:
        low, mid, high = st.percentiles(bond)
        lines.append(f"  {bond:14s}   {low:7.0f}  {mid:7.0f}  {high:7.0f}")
    if len(st.hybrid_gain):
        low, mid, high = np.percentile(100 * st.hybrid_gain, (5, 50, 95))
        lines.append(f"  hybrid gain      {low:6.0f}%  {mid:6.0f}%  {high:6.0f}%")
    return "\n".join(lines)


def validate() -> str:
    c = compare_song()
    lines = [
        "Exact solutions",
        f"  heated slab, 16 cells: largest error {slab_error(16):.3f} K",
        "  cosine source, relative error on 16/32/64 grids: "
        + ", ".join(f"{spreading_error(n):.1e}" for n in (16, 32, 64)),
        "Song & Yoon 2025 finite-element study (a simulation, not measurement)",
        f"  fitted on 4- and 8-high: sink {c.r_sink:.0f} mm2K/W, bond {c.k_bond:.2f} W/m/K",
        "  layers   paper min/max    model min/max    difference (K)",
    ]
    for n, (lo, hi) in SONG2025.items():
        a, b = c.predicted[n]
        tag = "" if n in (4, 8) else "   <- held out"
        lines.append(f"  {n:4d}    {lo:6.1f} {hi:6.1f}    {a:6.1f} {b:6.1f}    "
                     f"{a - lo:+5.1f} {b - hi:+6.1f}{tag}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="hbm-codesign", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="evaluate one scenario")
    run.add_argument("--file", type=Path, help="scenario JSON saved from the GUI")
    run.add_argument("--generation", choices=GENERATIONS)
    run.add_argument("--layers", type=int, choices=STACK_HEIGHTS)
    run.add_argument("--rate-gbps", type=float, help="defaults to the generation's rate")
    run.add_argument("--bond", choices=BONDS)
    run.add_argument("--cooling", choices=COOLING)
    run.add_argument("--workload", choices=WORKLOADS)
    run.add_argument("--demand", type=float, help="offered load, 0 to 1")
    run.add_argument("--uncertainty", type=int, metavar="N",
                     help="also sample the uncertain inputs N times")
    sub.add_parser("validate", help="run the validation checks")
    sub.add_parser("gui", help="open the desktop interface")
    args = p.parse_args(argv)
    if args.command == "validate":
        print(validate())
        return 0
    if args.command == "gui":
        from .gui.app import main as gui_main

        return gui_main()
    try:
        data = json.loads(args.file.read_text(encoding="utf-8")) if args.file else {}
        keys = ("generation", "layers", "rate_gbps", "bond", "cooling", "workload", "demand")
        given = {k: getattr(args, k) for k in keys if getattr(args, k) is not None}
        data |= given
        if "generation" in given and "rate_gbps" not in given:
            data["rate_gbps"] = GENERATIONS[given["generation"]].rate_gbps
        if "cooling" in given:
            data |= {"cooling_r": None, "coolant_c": None}
        if not args.file:
            data["name"] = f"{data.get('generation', 'HBM3E')} {data.get('layers', 12)}-high"
        if args.uncertainty is not None and args.uncertainty < 2:
            raise ValueError("--uncertainty needs at least 2 samples")
        scenario = Scenario.from_dict(data)
        print(report(evaluate(scenario)))
        if args.uncertainty:
            print(report_study(study(scenario, args.uncertainty)))
    except (OSError, ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
