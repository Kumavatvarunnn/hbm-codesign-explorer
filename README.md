# HBM Co-Design Explorer

A thermal, power and bandwidth model of High Bandwidth Memory stacks, with a desktop interface.

An HBM stack puts 8 to 16 DRAM dies on top of each other. The die at the bottom works as hard as the
others but has to push its heat up through every joint above it. Past 85 °C DRAM must refresh twice
as often, and past about 95 °C the load has to come down. So the bandwidth on the datasheet is not
always the bandwidth you can keep. This program estimates the difference.

![Overview tab](docs/images/gui_overview.png)

*A 12-high HBM3E stack on a cold plate with one busy bank quadrant. Left: the stack, drawn to scale.
Middle: temperature on the same height axis. Right: the hottest DRAM die, next to the base die.*

This is a model. Nothing was measured on hardware, and several inputs are assumptions. The Sources
tab says which.

## Results

Sustainable bandwidth of a 12-high HBM3E stack (9.2 Gb/s, 1,178 GB/s peak, 95 °C limit):

| Cooling | Micro-bump | Hybrid bond |
|---|---|---|
| Air heatsink, 88 mm²K/W | 361 GB/s | 450 GB/s |
| Cold plate, 35 mm²K/W | 844 GB/s | 1,092 GB/s |
| Advanced liquid, 15 mm²K/W | 1,119 GB/s | 1,119 GB/s |

![Bandwidth against stack height](docs/images/gui_design_space.png)

Hybrid bonding hardly matters at 8-high on a cold plate (+3%) and matters a lot at 12-high (+29%).
With good enough liquid cooling it stops mattering again until 16-high.

HBM4 has twice the interface width, but at the same energy per bit a 12-high HBM4 stack on the same
cold plate sustains the same bandwidth as HBM3E. Heat is the limit, not pins.

### How sure is that?

Not very, for any single number. Eleven of the inputs are uncertain, so the Uncertainty tab varies
them all together and reruns the design with both bond types:

![Uncertainty tab](docs/images/gui_uncertainty.png)

For the 12-high stack on a cold plate, micro-bumps sustain between 662 and 1,119 GB/s (5th to 95th
percentile, 200 samples). The gain from hybrid bonding has a median of 18% and runs from nothing to
38%. In about a quarter of the samples the micro-bump stack is not limited by heat at all, so there
is nothing to gain. The +29% above is one point in that range, not the answer.

The ranges are my judgement and are listed in the tab. They do not cover the error described under
Validation, which makes real tall stacks hotter than this.

## Running it

**Windows, without installing anything:** download `HBM-Explorer.exe` from the
[latest release](https://github.com/Kumavatvarunnn/hbm-codesign-explorer/releases/latest) and
double-click it. It is not code-signed, so Windows may ask you to confirm the first time. If Smart App
Control on Windows 11 blocks it, use Python instead.

**With Python 3.11 or later,** in a Command Prompt:

```
py -m pip install https://github.com/Kumavatvarunnn/hbm-codesign-explorer/archive/refs/heads/main.zip
py -m hbm_codesign.gui.app
```

On Linux or macOS, write `python3` instead of `py`.

**From source:**

```
git clone https://github.com/Kumavatvarunnn/hbm-codesign-explorer.git
cd hbm-codesign-explorer
pip install -e .
hbm-explorer
```

Without the interface:

```
hbm-codesign run --generation HBM4 --layers 16 --bond "Hybrid bond" --cooling "Advanced liquid"
hbm-codesign run --layers 12 --uncertainty 200
hbm-codesign validate
```

From Python:

```python
from hbm_codesign import Scenario, evaluate

r = evaluate(Scenario(layers=16, bond="Hybrid bond", demand=0.7))
print(r.t_max, r.bandwidth.delivered)
```

## Method

1. Bandwidth is the smallest of the offered load, what the data bus has left after refresh and
   scheduling losses, and what the row-activation timings (tRC, tFAW) allow.
2. Power per die follows from bandwidth. The total is anchored to a published measurement of an
   NVIDIA H200: 248 W at 4.52 TB/s over six stacks, or 6.86 pJ/bit.
3. Temperature comes from steady 3-D conduction on 32 x 32 cells per layer. The layers are laterally
   uniform, so a cosine transform turns the problem into independent 1-D systems.
4. Power rises slightly with temperature, which adds one small linear system.
5. If the hottest DRAM cell passes 85 °C, refresh doubles and step 1 changes. If it passes the limit,
   the load is reduced until it fits.

There is also a transient solver for bursty loads. Equations are in [docs/model.md](docs/model.md).

![Transient tab](docs/images/gui_transient.png)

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

```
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
