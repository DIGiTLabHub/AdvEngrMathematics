# pyright: reportAny=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportUnusedCallResult=false, reportMissingTypeStubs=false, reportUnusedImport=false

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent


def exact_solution(t: np.ndarray) -> np.ndarray:
    return np.exp(-2.0 * t)


def forward_euler(dt: float, t_end: float) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(0.0, t_end + 1.0e-12, dt)
    y = np.zeros_like(t)
    y[0] = 1.0
    for n in range(len(t) - 1):
        y[n + 1] = y[n] - 2.0 * dt * y[n]
    return t, y


def backward_euler(dt: float, t_end: float) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(0.0, t_end + 1.0e-12, dt)
    y = np.zeros_like(t)
    y[0] = 1.0
    factor = 1.0 / (1.0 + 2.0 * dt)
    for n in range(len(t) - 1):
        y[n + 1] = factor * y[n]
    return t, y


def improved_euler(dt: float, t_end: float) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(0.0, t_end + 1.0e-12, dt)
    y = np.zeros_like(t)
    y[0] = 1.0
    for n in range(len(t) - 1):
        predictor = y[n] - 2.0 * dt * y[n]
        y[n + 1] = y[n] + 0.5 * dt * (-2.0 * y[n] - 2.0 * predictor)
    return t, y


def make_figure(output_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "font.family": "serif",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    dt = 0.25
    t_end = 2.0
    t_f, y_f = forward_euler(dt, t_end)
    t_b, y_b = backward_euler(dt, t_end)
    t_h, y_h = improved_euler(dt, t_end)
    t_dense = np.linspace(0.0, t_end, 600)

    fig, ax = plt.subplots(figsize=(7.4, 4.8), constrained_layout=True)
    ax.plot(t_dense, exact_solution(t_dense), color="black", lw=2.4, label="Exact")
    ax.plot(t_f, y_f, "o-", color="#D95F02", lw=2.0, ms=5.5, label="Forward Euler")
    ax.plot(t_b, y_b, "s-", color="#1B9E77", lw=2.0, ms=5.0, label="Backward Euler")
    ax.plot(t_h, y_h, "^-", color="#7570B3", lw=2.0, ms=5.5, label="Improved Euler")

    ax.set_xlabel("t")
    ax.set_ylabel("y(t)")
    ax.set_xlim(0.0, t_end)
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title(r"$y'=-2y$, $y(0)=1$, step size $\Delta t=0.25$")

    fig.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    make_figure(ROOT / "part03topic11_euler_methods_comparison.pdf")


if __name__ == "__main__":
    main()
