# Validation

Run `hbm-codesign validate` to reproduce the first two sections, and `pytest` for the rest.

## Exact solutions

- **Heated slab.** Uniform generation, cooled on top: $T(z) = T_\infty + \dot q t/h + \dot q(t^2 -
  z^2)/2k$. The largest error is 0.049 K with 16 cells and falls 16-fold when the grid is refined
  4-fold, which is second order.
- **Lateral spreading.** A cosine-shaped heat flux on one face has a closed-form solution in
  $\cosh$ and $\sinh$. Relative error is 1.2e-4, 3.4e-5 and 9.2e-6 on 16, 32 and 64 cells per side.

## Published finite-element study

Song & Yoon (2025) simulated 4-, 8- and 12-high stacks and printed the minimum and maximum
temperature of each. This is a comparison between two simulations, not with hardware.

The paper gives geometry, conductivities and powers. It does not give the heatsink coefficient, and
its joints are detailed structures, not one conductivity. Those two unknowns were fitted to the 4-
and 8-high cases, giving 88 mm²K/W and 1.15 W/m/K. The 12-high case was then predicted.

| Stack | Paper min / max (°C) | Model min / max (°C) | Difference (K) |
|---|---|---|---|
| 4-high (fitted) | 53.7 / 60.9 | 52.7 / 63.0 | -1.0 / +2.1 |
| 8-high (fitted) | 60.2 / 78.2 | 60.3 / 77.3 | +0.1 / -0.9 |
| **12-high (predicted)** | **67.3 / 107.3** | **67.9 / 94.6** | **+0.6 / -12.7** |

The minimum is governed by the sink and is predicted well. The maximum is not. The paper reports that
most heat funnels through the TSV joints because the adhesive between them barely conducts. A uniform
joint layer cannot reproduce that.

The width of the TSV strip is also unstated in the paper. This project assumes 12% of the die.
Refitting with other widths moves the 12-high maximum from 91.5 °C (5%) to 104.7 °C (40%). The default
was not changed to improve the match, because nothing in the paper supports a particular value.

## Solver and grid

The fast solver and an independently assembled sparse matrix agree within 4e-12 K for random heating
of a 12-high stack. Heat leaving the boundaries equals heat supplied to 1 part in 10^14. Peak
temperature changes by 0.06 K between the default 32-cell grid and 96 cells.

## Plausibility

- With the cold plate, 54% of the reference stack's peak-to-sink resistance lies inside the stack.
  [Marvell](https://www.marvell.com/blogs/custom-hbm-system-base-die-power-thermals-ai-accelerators.html), citing Samsung work at ECTC 2026, quotes 57% for a stack in a 2.5D package. The
  definitions may differ and the cold-plate value here is assumed, so this is only a sanity check.
- Power equals the H200 measurement at the anchor by construction. That is calibration, not
  validation.
