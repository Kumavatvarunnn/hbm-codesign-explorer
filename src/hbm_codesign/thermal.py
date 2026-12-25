"""3-D conduction in a layered stack, discretised by cell-centred finite volumes.

Governing equation, with adiabatic side walls and convective top and bottom::

    cv dT/dt = div(k grad T) + q

Two solvers share one discretisation:

* :class:`ModalSolver` - every layer is laterally uniform, so a 2-D discrete cosine transform
  decouples the lateral modes exactly, leaving one tridiagonal system in z per mode. Fast.
* :func:`solve_sparse` - assembles the full sparse matrix and factorises it. Slow, and
  independent of the transform, so it is used to check the first.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.fft import dctn, idctn
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class Layer:
    """A laterally uniform layer. Units are SI."""

    name: str
    thickness: float
    k: float
    cv: float = 1.66e6
    cells: int = 1


@dataclass(frozen=True)
class Stack:
    """Layers from bottom to top plus boundary conditions (h in W/m2/K, T in C)."""

    layers: tuple[Layer, ...]
    lx: float
    ly: float
    nx: int
    ny: int
    h_top: float
    t_top: float
    h_bottom: float = 0.0
    t_bottom: float = 0.0

    @property
    def area(self) -> float:
        return self.lx * self.ly

    @property
    def cell_area(self) -> float:
        return self.area / (self.nx * self.ny)

    def z_cells(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per-cell thickness, conductivity and volumetric heat capacity."""
        dz = np.concatenate([np.full(la.cells, la.thickness / la.cells) for la in self.layers])
        k = np.concatenate([np.full(la.cells, la.k) for la in self.layers])
        cv = np.concatenate([np.full(la.cells, la.cv) for la in self.layers])
        return dz, k, cv

    def layer_slice(self, name: str) -> slice:
        """z-cell range of a named layer."""
        start = 0
        for la in self.layers:
            if la.name == name:
                return slice(start, start + la.cells)
            start += la.cells
        raise KeyError(name)

    def vertical_conductances(self) -> tuple[np.ndarray, float, float]:
        """Area conductances between z cells, and from the end cells to the boundaries."""
        dz, k, _ = self.z_cells()
        half = dz / (2 * k)
        between = 1.0 / (half[:-1] + half[1:])

        def boundary(h: float, r: float) -> float:
            return 0.0 if h <= 0 else 1.0 / (1.0 / h + r)

        return between, boundary(self.h_bottom, half[0]), boundary(self.h_top, half[-1])


class ModalSolver:
    """Cosine-transform solver. ``dt`` switches on the backward-Euler capacity term."""

    def __init__(self, stack: Stack, dt: float | None = None):
        if stack.h_top <= 0 and stack.h_bottom <= 0:
            raise ValueError("at least one convective boundary is needed for a unique solution")
        self.stack = stack
        dz, k, cv = stack.z_cells()
        self.nz = len(dz)
        g, g_bot, g_top = stack.vertical_conductances()
        mx = (2 - 2 * np.cos(np.pi * np.arange(stack.nx) / stack.nx)) / (stack.lx / stack.nx) ** 2
        my = (2 - 2 * np.cos(np.pi * np.arange(stack.ny) / stack.ny)) / (stack.ly / stack.ny) ** 2
        lam = my[:, None] + mx[None, :]
        diag = np.zeros(self.nz)
        diag[:-1] += g
        diag[1:] += g
        diag[0] += g_bot
        diag[-1] += g_top
        self.capacity = np.zeros(self.nz) if dt is None else cv * dz / dt
        full = (diag + self.capacity)[:, None, None] + (k * dz)[:, None, None] * lam[None]
        # Thomas factorisation, vectorised over the lateral modes.
        self.g = g
        self.pivot = np.empty_like(full)
        self.pivot[0] = full[0]
        for i in range(1, self.nz):
            self.pivot[i] = full[i] - g[i - 1] ** 2 / self.pivot[i - 1]
        self.boundary = np.zeros(self.nz)
        self.boundary[0] += g_bot * stack.t_bottom
        self.boundary[-1] += g_top * stack.t_top

    def solve_modes(self, rhs: np.ndarray) -> np.ndarray:
        """Solve for modal coefficients; ``rhs`` has shape (nz, ny, nx[, n])."""
        extra = (1,) * (rhs.ndim - 3)
        piv = self.pivot.reshape(self.pivot.shape + extra)
        y = np.empty_like(rhs)
        y[0] = rhs[0]
        for i in range(1, self.nz):
            y[i] = rhs[i] + self.g[i - 1] / piv[i - 1] * y[i - 1]
        y[-1] = y[-1] / piv[-1]
        for i in range(self.nz - 2, -1, -1):
            y[i] = (y[i] + self.g[i] * y[i + 1]) / piv[i]
        return y

    def steady(self, power: np.ndarray, boundary: bool = True) -> np.ndarray:
        """Temperature field for cell powers in watts, shape (nz, ny, nx)."""
        flux = power / self.stack.cell_area
        if boundary:
            flux = flux + self.boundary[:, None, None]
        modes = self.solve_modes(dctn(flux, axes=(1, 2), norm="ortho"))
        return idctn(modes, axes=(1, 2), norm="ortho")


def solve_sparse(stack: Stack, power: np.ndarray) -> np.ndarray:
    """Reference steady solve through an explicitly assembled sparse matrix."""
    dz, k, _ = stack.z_cells()
    nz, ny, nx = len(dz), stack.ny, stack.nx
    dx, dy = stack.lx / nx, stack.ly / ny
    idx = np.arange(nz * ny * nx).reshape(nz, ny, nx)
    g, g_bot, g_top = stack.vertical_conductances()
    shape = (nz, ny, nx)
    pairs = [
        (idx[:, :, :-1], idx[:, :, 1:], np.broadcast_to((k * dz * dy / dx)[:, None, None],
                                                        (nz, ny, nx - 1))),
        (idx[:, :-1, :], idx[:, 1:, :], np.broadcast_to((k * dz * dx / dy)[:, None, None],
                                                        (nz, ny - 1, nx))),
        (idx[:-1], idx[1:], np.broadcast_to((g * dx * dy)[:, None, None], (nz - 1, ny, nx))),
    ]
    a = np.concatenate([p[0].ravel() for p in pairs])
    b = np.concatenate([p[1].ravel() for p in pairs])
    c = np.concatenate([p[2].ravel() for p in pairs])
    diag = np.zeros(idx.size)
    np.add.at(diag, a, c)
    np.add.at(diag, b, c)
    rhs = power.astype(float).ravel().copy()
    for layer, cond, temp in ((0, g_bot, stack.t_bottom), (-1, g_top, stack.t_top)):
        diag[idx[layer].ravel()] += cond * dx * dy
        rhs[idx[layer].ravel()] += cond * dx * dy * temp
    n = idx.size
    mat = sparse.coo_matrix((-c, (a, b)), shape=(n, n))
    mat = (mat + mat.T + sparse.diags(diag)).tocsc()
    return spsolve(mat, rhs).reshape(shape)


def boundary_heat(stack: Stack, temp: np.ndarray) -> tuple[float, float]:
    """Heat leaving through the bottom and top faces, in watts."""
    _, g_bot, g_top = stack.vertical_conductances()
    q_bot = g_bot * stack.cell_area * float((temp[0] - stack.t_bottom).sum())
    q_top = g_top * stack.cell_area * float((temp[-1] - stack.t_top).sum())
    return q_bot, q_top
