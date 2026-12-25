# Model

## Heat conduction

Each layer has thickness $t$, conductivity $k$ and volumetric heat capacity $c_v$. Temperature obeys

$$c_v \frac{\partial T}{\partial t} = \nabla\cdot(k\nabla T) + q$$

with insulated sides and convection at the top, $-k\,\partial T/\partial z = h\,(T - T_\text{sink})$.

Integrating over a cell of height $\Delta z_i$ gives a balance per unit area. Between cells $i$ and
$i+1$, half-cell resistances add in series:

$$g_{i} = \left(\frac{\Delta z_i}{2k_i} + \frac{\Delta z_{i+1}}{2k_{i+1}}\right)^{-1}$$

This handles silicon next to a poorly conducting joint without error in one dimension.

### Fast solution

With insulated sides, the cosine modes $\cos(\pi m x/L_x)\cos(\pi n y/L_y)$ are exact eigenvectors of
the discrete lateral operator, with eigenvalue

$$\lambda_{mn} = \frac{2-2\cos(\pi m/N_x)}{\Delta x^2} + \frac{2-2\cos(\pi n/N_y)}{\Delta y^2}$$

Each mode then satisfies its own tridiagonal system in $z$, with diagonal
$g_{i-1} + g_i + k_i\Delta z_i\lambda_{mn}$, solved by the Thomas algorithm for all modes at once.
This is the same discrete problem as the full sparse matrix, not an approximation to it, and the test
suite checks that. It requires each layer to be laterally uniform.

### Joints

A joint has resistance $R''$ in mm²K/W, entered as an effective conductivity $k = t/(R''_\text{bond} +
R''_\text{BEOL})$. A one-dimensional estimate shows why height matters. If $N$ dies each dissipate
$P$ and the base die $P_b$, the joint below die $j$ carries $P_b + (j-1)P$, so the rise across all
joints is

$$\Delta T = \frac{R''}{A}\sum_{j=1}^{N}\left[P_b + (j-1)P\right]
= \frac{R''}{A}\left[N P_b + \frac{N(N-1)}{2}P\right]$$

It grows with $N^2$ at fixed power per die, and with $N$ at fixed stack power.

## Power

Six HBM3E stacks in an H200 were measured at 248 W while delivering 4.52 TB/s (Olgun et al.), so

$$E = \frac{248\ \text{W}}{4.52\times10^{12}\times 8\ \text{bit/s}} = 6.86\ \text{pJ/bit}$$

including background power. The model splits it as follows.

| Part | Basis | Value |
|---|---|---|
| Background, including refresh | assumed 15% at the anchor | 0.775 W per core die |
| of which refresh at 1x | assumed 30% of background | 0.233 W per core die |
| Activation | 1.21/3.92 of dynamic energy, from HBM2 (O'Connor et al.) | 1.80 pJ/bit at 4 reads per activation |
| Data movement | remainder | 4.03 pJ/bit |

Activation energy scales as $4/r$ for $r$ reads per activation. Refresh power scales with refresh
rate. The base die takes an assumed 35% of data energy. In each core die, 25% of power is placed on
the central TSV strip, as in Song & Yoon.

Power rises with temperature at 0.10%/K, from the 3.9% rise in HBM2 read current measured between 48
and 86 °C. With $p = p_0\,[1 + \beta(T_\text{die} - T_\text{ref})]$ and
$T_\text{die} = T_\text{sink} + Rp$, the coupled state is one linear system:

$$(I - \beta\,\text{diag}(p_0)R)\,p = p_0\,[1 + \beta(T_\text{sink} - T_\text{ref})]$$

There is no steady state when the spectral radius of $\beta\,\text{diag}(p_0)R$ reaches 1. The code
reports that as thermal runaway.

## Bandwidth

Peak bandwidth is $B = W r/8$ for $W$ data pins at $r$ Gb/s. Delivered bandwidth is the smallest of
three values:

1. **Offered load.**
2. **Data bus:** $B\,\eta\,(1 - m\,t_\text{RFC}/t_\text{REFI})$ with all-bank refresh, where $m$ is the
   refresh multiplier and $\eta = 0.95$ an assumed scheduling efficiency. Per-bank refresh leaves the
   bus free, so the bracket becomes 1.
3. **Row activation:** 32 bytes x reads per activation x the activation rate allowed by
   $\min(4/t_\text{FAW},\ N_\text{banks}/t_\text{RC})$ per pseudo-channel. Per-bank refresh commands
   take activation slots and occupy banks.

## Refresh and throttling

Refresh runs at 1x up to 85 °C, 2x up to 95 °C and 4x beyond. This couples in both directions: hotter
memory refreshes more often, which heats it further. Naive iteration can alternate forever between
"cool at 1x" and "hot at 2x". Instead, the solver picks the slowest refresh rate whose own
temperature band contains the temperature it produces. If none does, it reduces the load by bisection
until one does, and keeps the band that delivers the most.

By default the design limit is 95 °C, so the 4x step is unused unless the limit is raised.

## Transient

Backward Euler adds $c_v\Delta z/\Delta t$ to the diagonal and is stable for any step. The controller
samples temperature each step, raises refresh at once, lowers it 2 K below the threshold, and cuts or
restores load in small steps around the limit.

## Uncertainty

`uncertainty.py` draws eleven inputs from uniform ranges by Latin hypercube sampling and finds the
sustainable bandwidth of each draw with micro-bumps and with hybrid bonds. Using the same draw for
both removes the shared variation from their difference. The ranges are in `SPREADS`, with a reason
for each. They are judgement, not measured distributions, and the inputs are treated as independent.

The study uses 16 x 16 cells per layer instead of 32 x 32, which changes the reference case by 0.5%.
A second seed moves the micro-bump percentiles by up to 21 GB/s, and 400 samples instead of 200 by up
to 30 GB/s (3%).

The reference case (844 GB/s) sits below the median (948 GB/s) mainly because its TSV strip covers
12% of the die, near the narrow end of the sampled 5 to 40%. A narrow strip concentrates heat.
