# pyright: reportAny=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false, reportUnusedCallResult=false, reportMissingTypeStubs=false, reportUnusedImport=false

from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent


def transport_solution(x: np.ndarray, t: float) -> np.ndarray:
    return np.sin(2 * np.pi * (x - np.exp(t) + 1.0))


def make_transport_figure(output_path: Path) -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "font.family": "serif",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, (ax_chars, ax_profiles) = plt.subplots(
        1, 2, figsize=(11.5, 4.6), constrained_layout=True
    )

    t_vals = np.linspace(0.0, 1.05, 250)
    xi_vals = np.arange(-0.5, 2.01, 0.25)
    for i, xi in enumerate(xi_vals):
        x_vals = np.exp(t_vals) + xi
        color = "#2C7FB8" if np.isclose(xi % 0.5, 0.0) else "#A6CEE3"
        lw = 1.8 if np.isclose(xi % 0.5, 0.0) else 0.9
        ax_chars.plot(x_vals, t_vals, color=color, lw=lw)
        if i < len(xi_vals) - 2:
            ax_chars.text(
                x_vals[-1] + 0.03,
                t_vals[-1],
                rf"$\xi={xi:.2f}$",
                fontsize=8,
                va="center",
            )

    ax_chars.set_xlim(0.15, 4.0)
    ax_chars.set_ylim(0.0, 1.08)
    ax_chars.set_xlabel("x")
    ax_chars.set_ylabel("t")
    ax_chars.set_title(r"Characteristics: $x-e^t=\xi$")
    ax_chars.grid(alpha=0.25, linewidth=0.6)

    x = np.linspace(0.0, 3.0, 1000)
    profile_times = [0.0, 0.25, 0.55, 0.9]
    colors = ["#1B9E77", "#D95F02", "#7570B3", "#E7298A"]
    for t, color in zip(profile_times, colors):
        ax_profiles.plot(
            x, transport_solution(x, t), lw=2.2, color=color, label=rf"$t={t:.2f}$"
        )

    ax_profiles.axhline(0.0, color="black", lw=0.8)
    ax_profiles.set_xlim(0.0, 3.0)
    ax_profiles.set_ylim(-1.15, 1.15)
    ax_profiles.set_xlabel("x")
    ax_profiles.set_ylabel("u(x,t)")
    ax_profiles.set_title(r"Translated profiles: $u(x,t)=\sin(2\pi(x-e^t+1))$")
    ax_profiles.grid(alpha=0.25, linewidth=0.6)
    ax_profiles.legend(frameon=False, loc="upper right")

    fig.suptitle("First-order PDE example from Topic 10", fontsize=13)
    fig.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def membrane_solution(x: np.ndarray, y: np.ndarray, t: float) -> np.ndarray:
    a = b = c = 1.0
    omega_11 = c * np.sqrt((np.pi / a) ** 2 + (np.pi / b) ** 2)
    omega_21 = c * np.sqrt((2 * np.pi / a) ** 2 + (np.pi / b) ** 2)
    return 2.0 * np.cos(omega_11 * t) * np.sin(np.pi * x / a) * np.sin(
        np.pi * y / b
    ) - 3.0 * np.cos(omega_21 * t) * np.sin(2 * np.pi * x / a) * np.sin(np.pi * y / b)


def make_membrane_figure(output_path: Path) -> None:
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    plt.rcParams.update({"font.size": 11, "font.family": "serif"})

    t = 0.15
    x = np.linspace(0.0, 1.0, 220)
    y = np.linspace(0.0, 1.0, 220)
    X, Y = np.meshgrid(x, y)
    Z = membrane_solution(X, Y, t)
    amplitude = np.max(np.abs(Z))

    fig = plt.figure(figsize=(11.5, 4.8), constrained_layout=True)
    ax_surface = fig.add_subplot(1, 2, 1, projection="3d")
    ax_contour = fig.add_subplot(1, 2, 2)

    surface = ax_surface.plot_surface(
        X,
        Y,
        Z,
        cmap="coolwarm",
        linewidth=0,
        antialiased=True,
        alpha=0.96,
    )
    ax_surface.set_xlabel("x")
    ax_surface.set_ylabel("y")
    ax_surface.set_zlabel("u")
    ax_surface.set_xlim(0.0, 1.0)
    ax_surface.set_ylim(0.0, 1.0)
    ax_surface.set_zlim(-amplitude, amplitude)
    ax_surface.view_init(elev=27, azim=-58)
    ax_surface.set_title(r"Surface snapshot at $t=0.15$")

    levels = np.linspace(-amplitude, amplitude, 13)
    contour = ax_contour.contourf(X, Y, Z, levels=levels, cmap="coolwarm")
    nodal = ax_contour.contour(X, Y, Z, levels=[0.0], colors="black", linewidths=1.2)
    ax_contour.clabel(nodal, fmt={0.0: "nodal line"}, inline=True, fontsize=9)
    ax_contour.set_xlabel("x")
    ax_contour.set_ylabel("y")
    ax_contour.set_aspect("equal")
    ax_contour.set_title("Contour view of two-mode superposition")

    fig.colorbar(surface, ax=ax_surface, shrink=0.7, pad=0.08)
    fig.colorbar(contour, ax=ax_contour, shrink=0.9, pad=0.03)
    fig.suptitle(
        r"Rectangular membrane: $u=2\cos(\omega_{11}t)\sin(\pi x)\sin(\pi y)-3\cos(\omega_{21}t)\sin(2\pi x)\sin(\pi y)$",
        fontsize=12,
    )
    fig.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    make_transport_figure(ROOT / "part03topic10_transport_characteristics.pdf")
    make_membrane_figure(ROOT / "part03topic10_rectangular_membrane_twomode.pdf")


if __name__ == "__main__":
    main()
