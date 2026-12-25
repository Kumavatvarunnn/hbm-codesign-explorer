# HBM Thermal & Performance Co-Design Explorer

How much of an HBM stack's bandwidth can you use before it gets too hot? This desktop tool couples a
3-D heat-conduction model of the stack to its power, refresh and bandwidth, so you can change the
stack height, die bonding, cooling or workload and see what the design sustains.

![Overview of the application](docs/images/gui_overview.png)

> This is a modelling project. Nothing here was measured on hardware, and no TCAD or commercial
> finite-element tool was used. Several inputs are assumptions, and each one is labelled as such.

## What it shows

For a 12-high HBM3E stack at 9.2 Gb/s with a 95 °C limit, under the default assumptions:

| Cooling (assumed resistance) | Micro-bump joints | Hybrid-bonded joints |
|---|---|---|
| Air heatsink (88 mm²K/W) | 361 GB/s | 450 GB/s |
| Cold plate (35 mm²K/W) | 844 GB/s | 1,092 GB/s |
| Advanced liquid (15 mm²K/W) | 1,119 GB/s | 1,119 GB/s |

The interface peak is 1,178 GB/s. Three things follow from the model:

- **Joints matter as stacks grow.** Heat from the lowest die crosses every joint above it. On the
  cold plate, hybrid bonding adds 29% to sustainable bandwidth at 12-high, but only 3% at 8-high.
- **Once a design is limited by heat, a wider interface adds nothing.** At equal energy per bit, a
  12-high HBM4 stack sustains the same bandwidth as HBM3E on the same cold plate.
- **Placement helps.** Sending more traffic to the dies nearest the cooler raises sustainable
  bandwidth from 844 to 926 GB/s at the extreme setting.

Energy per bit is the most influential input, so treat the absolute numbers as estimates and rely
more on the comparisons.

## Run it

You need Python 3.11 or later.

```bash
git clone https://github.com/Kumavatvarunnn/hbm-codesign-explorer.git
cd hbm-codesign-explorer
python -m venv .venv
.venv\Scripts\activate          # Windows; use: source .venv/bin/activate on Linux or macOS
pip install -e .
hbm-explorer                    # desktop interface
```

With [uv](https://docs.astral.sh/uv/), which also fetches Python if you have none, replace the last
four lines with `uv run hbm-explorer`.

The model also runs without the interface:

```bash
hbm-codesign run --generation HBM4 --layers 16 --bond "Hybrid bond" --cooling "Advanced liquid"
hbm-codesign validate
```

```python
from hbm_codesign import Scenario, evaluate

result = evaluate(Scenario(layers=16, bond="Hybrid bond", demand=0.7))
print(result.t_max, result.bandwidth.delivered)
```

## The interface

| Tab | Shows |
|---|---|
| Overview | Hottest die and the temperature of every die |
| Thermal maps | Any die in plan view, plus a cross-section, with a temperature readout |
| Bandwidth | What refresh, scheduling, row activation and temperature leave of the peak |
| Design space | Sustainable bandwidth for every height, bond and cooling combination |
| Compare | Up to six pinned scenarios next to the current one |
| Transient | Bursty load with a refresh and throttling controller |
| Sensitivity | Which uncertain inputs move the peak temperature most |
| Sources | Every input, with its origin |

Scenarios save to JSON, results export to CSV and figures to PNG or SVG.

![Design space](docs/images/gui_design_space.png)
![Transient with throttling](docs/images/gui_transient.png)

## How it works

```mermaid
flowchart LR
    S[Scenario] --> G[Stack geometry<br/>and cooling]
    S --> B[Bandwidth<br/>refresh, tFAW, tRC]
    G --> R[Thermal response<br/>3-D finite volume]
    B --> P[Power per die<br/>anchored to H200]
    R --> C[Coupled solve<br/>power rises with temperature]
    P --> C
    C --> D{Peak DRAM<br/>temperature}
    D -- above 85 °C --> X[Faster refresh] --> B
    D -- above limit --> T[Reduce load] --> B
    D -- within band --> O[Operating point]
```

The heat equation is solved on 32 x 32 cells per layer. Because each layer is laterally uniform, a
cosine transform splits the problem into independent one-dimensional systems, and a design point
takes roughly 10 to 110 ms. The equations and derivations are in [docs/model.md](docs/model.md).

## Validation

| Check | Result |
|---|---|
| Uniformly heated slab, exact solution | 0.049 K error with 16 cells, second-order convergence |
| Lateral heat spreading, exact solution | 9e-6 relative error on a 64-cell grid |
| Fast solver against an assembled sparse matrix | agree within 4e-12 K |
| Energy balance | closes to 1e-14 |
| Published finite-element study, 12-high case held out of the fit | minimum +0.6 K, **maximum -12.7 K** |

![Validation](docs/images/validation.png)

The last row matters most. The model underpredicts the hottest point of the published 12-high stack
by 12.7 K, a fifth of its rise above ambient. That study finds heat funnelling through the TSV
joints, whereas this model gives each joint layer one uniform conductivity. Expect real tall stacks
to run hotter than shown. [docs/validation.md](docs/validation.md) has the details.

## Limitations

- Joint layers are laterally uniform, which understates hot spots in tall stacks (see above).
- The neighbouring processor is a fixed temperature offset, not a modelled die. Heat flow into the
  interposer and the mould is ignored.
- Total power is anchored to published H200 measurements. Its split between dies and functions is
  mostly assumed, and the same energy per bit is used for HBM3, HBM3E and HBM4.
- Bandwidth uses closed-form limits, not a cycle-accurate simulator. tRC and tFAW are estimates taken
  from Ramulator 2, not JEDEC values.
- Refresh doubling at 85 °C is standard practice. The 4x step above 95 °C is an assumption.
- The transient model holds the sink resistance constant, so it covers milliseconds, not the slow
  warm-up of a cold plate.

## Tests

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

## Sources

The main ones are JEDEC JESD238 and JESD270-4 (through their press releases and
[Ramulator 2](https://github.com/CMU-SAFARI/ramulator2)),
[Olgun et al. 2026](https://arxiv.org/abs/2610.14244) for measured HBM power,
[Song & Yoon 2025](https://doi.org/10.5573/JSTS.2025.25.2.142) for stack geometry and the benchmark,
and [this 2025 review](https://www.mdpi.com/2079-9292/14/13/2682) for measured joint resistances.
The full list, input by input, is in [parameters.py](src/hbm_codesign/parameters.py).

## License

MIT. See [LICENSE](LICENSE).
