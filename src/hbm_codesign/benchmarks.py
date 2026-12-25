"""Checks against exact solutions and against one published finite-element study.

Song & Yoon (JSTS 25(2), 2025) report minimum and maximum temperatures of 4-, 8- and 12-high
stacks but not the heatsink coefficient, the TSV layout or an effective bond conductivity.
Two unknowns are therefore fitted to the 4- and 8-high cases, and the 12-high case, which the
fit never sees, is predicted. This compares one simulation with another. It is not a comparison
with measured hardware.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .model import source_shapes
from .thermal import Layer, ModalSolver, Stack, boundary_heat, solve_sparse

#: layers -> (minimum, maximum) temperature in C, as printed in the paper
SONG2025 = {4: (53.7, 60.9), 8: (60.2, 78.2), 12: (67.3, 107.3)}


def song_model(layers: int, r_sink: float, k_bond: float, grid: int = 32) -> tuple[float, float]:
    """(min, max) die temperature for the paper's geometry, conductivities and powers.

    ``r_sink`` is in mm2K/W above the TIM and ``k_bond`` in W/m/K. The TSV strip width is this
    project's assumption because the paper does not give it.
    """
    um = 1e-6
    stack_layers = [Layer("base", 32 * um, 148.0)]
    for i in range(layers):
        stack_layers.append(Layer(f"bond{i}", 15 * um, k_bond))
        stack_layers.append(Layer(f"core{i}", (156 if i == layers - 1 else 32) * um, 148.0))
    stack_layers.append(Layer("tim", 50 * um, 2.0))
    stack = Stack(tuple(stack_layers), 11e-3, 11e-3, grid, grid, 1 / (r_sink * 1e-6), 45.0)
    tsv, bank = source_shapes(grid, 1.0)
    power = np.zeros((len(stack_layers), grid, grid))
    power[0] = 2.0 * tsv
    for i in range(layers):
        power[2 + 2 * i] = 0.5 * tsv + 1.5 * bank
    dies = ModalSolver(stack).steady(power)[:-1]
    return float(dies.min()), float(dies.max())


@dataclass(frozen=True)
class SongComparison:
    r_sink: float
    k_bond: float
    predicted: dict[int, tuple[float, float]]


def compare_song(fit_on: tuple[int, ...] = (4, 8)) -> SongComparison:
    """Fit sink resistance and bond conductivity on ``fit_on``; predict every stack."""

    def residual(x: np.ndarray) -> np.ndarray:
        r, k = np.exp(x)
        return np.concatenate(
            [np.subtract(song_model(n, r, k), SONG2025[n]) for n in fit_on]
        )

    fit = least_squares(residual, np.log([80.0, 1.0]))
    r, k = np.exp(fit.x)
    return SongComparison(float(r), float(k), {n: song_model(n, r, k) for n in SONG2025})


def slab_error(cells: int = 8) -> float:
    """Largest error (K) for a uniformly heated slab cooled on top, against T(z) exactly."""
    t, k, h, q = 1e-3, 5.0, 1e4, 50.0
    stack = Stack((Layer("s", t, k, cells=cells),), 1e-2, 1e-2, 8, 8, h, 25.0)
    temp = ModalSolver(stack).steady(np.full((cells, 8, 8), q / (cells * 64)))
    qv = q / (1e-4 * t)
    z = (np.arange(cells) + 0.5) * t / cells
    exact = 25.0 + qv * t / h + qv * (t**2 - z**2) / (2 * k)
    return float(np.abs(temp - exact[:, None, None]).max())


def spreading_error(n: int) -> float:
    """Relative error for a cosine-shaped source on a slab's lower face, against the exact field.

    With flux q0 cos(pi x / L) entering at z = 0 and convection at z = t, separation of variables
    gives T = A cosh(m z) + B sinh(m z) times cos(pi x / L), m = pi / L.
    """
    length, t, k, h, q0 = 1e-2, 2e-3, 100.0, 2e4, 1e5
    cells = n // 2
    stack = Stack((Layer("s", t, k, cells=cells),), length, length, n, n, h, 0.0)
    edges = np.linspace(0, length, n + 1)
    flux = q0 * length / np.pi * np.diff(np.sin(np.pi * edges / length)) * length / n
    power = np.zeros((cells, n, n))
    power[0] = flux[None, :]
    temp = ModalSolver(stack).steady(power)
    m = np.pi / length
    ch, sh = np.cosh(m * t), np.sinh(m * t)
    b = -q0 / (k * m)
    a = -b * (k * m * ch + h * sh) / (k * m * sh + h * ch)
    z = (np.arange(cells) + 0.5) * t / cells
    x = 0.5 * (edges[1:] + edges[:-1])
    exact = (a * np.cosh(m * z) + b * np.sinh(m * z))[:, None] * np.cos(m * x)[None]
    # The source sits at the first cell centre, not on the face, so compare away from it.
    keep = z > t / 4
    return float(np.abs(temp[keep, 0] - exact[keep]).max() / np.abs(exact[keep]).max())


def solver_agreement(stack: Stack, power: np.ndarray) -> tuple[float, float]:
    """(largest modal-minus-sparse difference in K, relative energy imbalance)."""
    modal = ModalSolver(stack).steady(power)
    diff = float(np.abs(modal - solve_sparse(stack, power)).max())
    out = sum(boundary_heat(stack, modal))
    return diff, abs(out - power.sum()) / power.sum()
