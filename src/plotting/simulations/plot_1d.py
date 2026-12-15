"""
Functions for plotting 1D simulation results.
"""

import matplotlib.pyplot as plt
from pathlib import Path

# ============================================================
# PRESSÃO
# ===========================================================
def plot_pressure_1d(
    x_values,
    pressure_values,
    time_steps,
    figures_directory,
):
    """
    Plots dimensionless pressure profiles at different times.
    """

    fig, ax = plt.subplots(
        dpi=300,
        figsize=(8, 6),
    )

    for day in time_steps:
        ax.plot(
            x_values,
            pressure_values[day - 1],
            label=f"t = {day} days",
        )

    ax.set_xlabel(r"$X$")
    ax.set_ylabel(r"Dimensionless pressure, $P$")
    ax.set_xlim(x_values.min(), x_values.max())

    ax.minorticks_on()
    ax.grid(True)

    ax.legend()

    fig.tight_layout()

    figures_directory = Path(figures_directory)
    figures_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = (
        figures_directory
        / "cyclic-dimensionless-ideal-transient-robin-pressure-1d.png"
    )

    fig.savefig(
        filename,
        dpi=300,
    )

    plt.close(fig)

def plot_pressure_regime_cicle1(
    pressure_values,
    x_values,
    time_days,
    regime_names,
    figures_directory,
):
    """
    Plots 1D pressure profiles separated by operating regime in the first cicle.
    """

    regime_order = [
        "injection",
        "stop",
        "production",
    ]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 5),
        sharey=True,
    )

    for ax, regime_name in zip(axes, regime_order):

        for pressure, day, current_regime in zip(
            pressure_values,
            time_days,
            regime_names,
        ):

            if current_regime != regime_name:
                continue

            ax.plot(
                x_values,
                pressure,
                linewidth=2,
                label=f"Day {day}",
            )

        ax.set_title(regime_name.capitalize())
        ax.set_xlabel(r"$X$")
        ax.set_xlim(0, 1)
        ax.grid(True)
        ax.legend()

    axes[0].set_ylabel(r"Dimensionless pressure, $P$")

    fig.suptitle(
        "Dimensionless pressure profiles by operating regime"
    )

    fig.tight_layout()

    figures_directory = Path(figures_directory)
    figures_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        figures_directory
        / "cyclic-dimensionless-ideal-transient-robin-pressure-regimes-1d.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

def _plot_pressure_days_by_regime(
    x_values,
    pressure_values,
    days_by_regime,
    figures_directory,
    filename,
    title,
):
    """
    Plots selected pressure profiles in three panels,
    separated by operating regime.
    """

    regime_order = [
        "injection",
        "stop",
        "production",
    ]

    regime_titles = {
        "injection": "Injection",
        "stop": "Stop",
        "production": "Production",
    }

    fig, axes = plt.subplots(
        1,
        3,
        dpi=300,
        figsize=(18, 5),
        sharey=True,
    )

    for ax, regime in zip(axes, regime_order):

        for day in days_by_regime[regime]:

            pressure = pressure_values[day - 1]

            # Cycle number: days 1-89 belong to cycle 1,
            # days 90-179 to cycle 2, and so on.
            cycle = day // 90 + 1

            ax.plot(
                x_values,
                pressure,
                linewidth=1.8,
                label=f"Day {day} (Cycle {cycle})",
            )

        ax.set_title(regime_titles[regime])
        ax.set_xlabel(r"$X$")
        ax.set_xlim(0, 1)
        ax.grid(True)
        ax.legend(fontsize=8)

    axes[0].set_ylabel(r"Dimensionless pressure, $P$")

    fig.suptitle(title)

    fig.tight_layout()

    figures_directory = Path(figures_directory)
    figures_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        figures_directory / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

def plot_pressure_all_cycles_regimes_1d(
    x_values,
    pressure_values,
    figures_directory,
):
    """
    Plots pressure profiles from all four cycles,
    separated by operating regime.
    """

    days_by_regime = {
        "injection": [
            1, 15, 29,
            90, 105, 119,
            180, 195, 209,
            270, 285, 299,
        ],
        "stop": [
            30, 45, 59,
            120, 135, 149,
            210, 225, 239,
            300, 315, 329,
        ],
        "production": [
            60, 75, 89,
            150, 165, 179,
            240, 255, 269,
            330, 345, 359,
        ],
    }

    _plot_pressure_days_by_regime(
        x_values=x_values,
        pressure_values=pressure_values,
        days_by_regime=days_by_regime,
        figures_directory=figures_directory,
        filename="cyclic-dimensionless-pressure-all-cycles-regimes-1d.png",
        title="Dimensionless pressure profiles over four cycles",
    )

def plot_pressure_stage_starts_1d(
    x_values,
    pressure_values,
    figures_directory,
):
    """
    Plots the first saved pressure profile of each
    operating stage in the four cycles.
    """

    days_by_regime = {
        "injection": [1, 90, 180, 270],
        "stop": [30, 120, 210, 300],
        "production": [60, 150, 240, 330],
    }

    _plot_pressure_days_by_regime(
        x_values=x_values,
        pressure_values=pressure_values,
        days_by_regime=days_by_regime,
        figures_directory=figures_directory,
        filename="cyclic-dimensionless-pressure-stage-starts-1d.png",
        title="Dimensionless pressure at the beginning of each stage",
    )

def plot_pressure_comparison_1d(
    x_values,
    pressure_values,
    pressure_dimensional_values,
    p_c,
    time_steps,
    figures_directory,
):
    """
    Compares dimensionless pressure with dimensional pressure
    converted back to dimensionless form.
    """

    fig, ax = plt.subplots(
        dpi=300,
        figsize=(8, 6),
    )

    for day in time_steps:

        # Dimensionless pressure
        ax.plot(
            x_values,
            pressure_values[day - 1],
            linewidth=2,
            label=f"Dimensionless: t = {day} days",
        )

        # Dimensional pressure converted to dimensionless
        ax.plot(
            x_values,
            pressure_dimensional_values[day - 1] / p_c,
            linestyle="--",
            linewidth=2,
            label=f"Dimensional: t = {day} days",
        )

    ax.set_xlabel(r"$X$")
    ax.set_ylabel(r"Pressure / $p_c$")
    ax.set_xlim(x_values.min(), x_values.max())

    ax.minorticks_on()
    ax.grid(True)

    ax.legend()

    fig.tight_layout()

    figures_directory = Path(figures_directory)
    figures_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = (
        figures_directory
        / "comparison-dimensionless-dimensional-pressure-cyclic-transient-robin.png"
    )

    fig.savefig(
        filename,
        dpi=300,
    )

    plt.close(fig)

# ============================================================
def plot_velocity_regime_cicle1(
    x_values,
    velocity_values,
    figures_directory,
):
    regimes = {
        "Injection": [1, 10, 20, 29],
        "Stop": [30, 40, 50, 59],
        "Production": [60, 70, 80, 89],
    }

    fig, axes = plt.subplots(
        1,
        3,
        dpi=300,
        figsize=(15, 5),
        sharey=True,
    )

    for ax, (regime, days) in zip(axes, regimes.items()):

        for day in days:
            ax.plot(
                x_values,
                velocity_values[day - 1],
                linewidth=2,
                label=f"Day {day}",
            )

        ax.set_title(regime)
        ax.set_xlabel(r"$X$")
        ax.set_xlim(0, 1)
        ax.grid(True)
        ax.legend()

    axes[0].set_ylabel(r"Dimensionless Darcy velocity, $U$")

    fig.suptitle(
        "Dimensionless Darcy velocity profiles by operating regime"
    )

    fig.tight_layout()

    fig.savefig(
        figures_directory
        / "cyclic-dimensionless-ideal-transient-robin-velocity-by-regime-1d.png"
    )

    plt.close(fig)

def plot_velocity_1d(
    x_values,
    velocity_values,
    time_steps,
    figures_directory,
):
    """
    Plots dimensionless Darcy velocity profiles at different times.
    """

    fig, ax = plt.subplots(
        dpi=300,
        figsize=(8, 6),
    )

    for day in time_steps:
        ax.plot(
            x_values,
            velocity_values[day - 1],
            label=f"t = {day} days",
        )

    ax.set_xlabel(r"$X$")
    ax.set_ylabel(r"Dimensionless Darcy velocity, $U$")
    ax.set_xlim(x_values.min(), x_values.max())

    ax.minorticks_on()
    ax.grid(True)

    ax.legend()

    fig.tight_layout()

    figures_directory = Path(figures_directory)
    figures_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = (
        figures_directory
        / "cyclic-dimensionless-ideal-transient-robin-velocity-1d.png"
    )

    fig.savefig(
        filename,
        dpi=300,
    )

    plt.close(fig)

def plot_velocity_comparison_1d(
    x_values,
    velocity_values,
    velocity_dimensional_values,
    u_c,
    time_steps,
    figures_directory,
):
    """
    Compares dimensionless Darcy velocity with dimensional velocity
    converted back to dimensionless form.
    """

    fig, ax = plt.subplots(
        dpi=300,
        figsize=(8, 6),
    )

    for day in time_steps:

        # Dimensionless velocity
        ax.plot(
            x_values,
            velocity_values[day - 1],
            linewidth=2,
            label=f"Dimensionless: t = {day} days",
        )

        # Dimensional velocity converted to dimensionless
        ax.plot(
            x_values,
            velocity_dimensional_values[day - 1] / u_c,
            linestyle="--",
            linewidth=2,
            label=f"Dimensional: t = {day} days",
        )

    ax.set_xlabel(r"$X$")
    ax.set_ylabel(r"$U = u/u_c$")
    ax.set_xlim(x_values.min(), x_values.max())

    ax.minorticks_on()
    ax.grid(True)

    ax.legend()

    fig.tight_layout()

    figures_directory = Path(figures_directory)
    figures_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    filename = (
        figures_directory
        / "comparison-dimensionless-dimensional-velocity-cyclic-transient-robin.png"
    )

    fig.savefig(
        filename,
        dpi=300,
    )

    plt.close(fig)


def _plot_velocity_days_by_regime(
    x_values,
    velocity_values,
    days_by_regime,
    figures_directory,
    filename,
    title,
):
    """
    Plots selected velocity profiles in three panels,
    separated by operating regime.
    """

    regime_order = [
        "injection",
        "stop",
        "production",
    ]

    regime_titles = {
        "injection": "Injection",
        "stop": "Stop",
        "production": "Production",
    }

    fig, axes = plt.subplots(
        1,
        3,
        dpi=300,
        figsize=(18, 5),
        sharey=True,
    )

    for ax, regime in zip(axes, regime_order):

        for day in days_by_regime[regime]:

            velocity = velocity_values[day - 1]
            cycle = day // 90 + 1

            ax.plot(
                x_values,
                velocity,
                linewidth=1.8,
                label=f"Day {day} (Cycle {cycle})",
            )

        ax.set_title(regime_titles[regime])
        ax.set_xlabel(r"$X$")
        ax.set_xlim(0, 1)
        ax.grid(True)
        ax.legend(fontsize=8)

    axes[0].set_ylabel(r"Dimensionless Darcy velocity, $U$")

    fig.suptitle(title)

    fig.tight_layout()

    figures_directory = Path(figures_directory)
    figures_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        figures_directory / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_velocity_all_cycles_regimes_1d(
    x_values,
    velocity_values,
    figures_directory,
):
    """
    Plots velocity profiles from all four cycles,
    separated by operating regime.
    """

    days_by_regime = {
        "injection": [
            1, 15, 29,
            90, 105, 119,
            180, 195, 209,
            270, 285, 299,
        ],
        "stop": [
            30, 45, 59,
            120, 135, 149,
            210, 225, 239,
            300, 315, 329,
        ],
        "production": [
            60, 75, 89,
            150, 165, 179,
            240, 255, 269,
            330, 345, 359,
        ],
    }

    _plot_velocity_days_by_regime(
        x_values=x_values,
        velocity_values=velocity_values,
        days_by_regime=days_by_regime,
        figures_directory=figures_directory,
        filename="cyclic-dimensionless-velocity-all-cycles-regimes-1d.png",
        title="Dimensionless Darcy velocity profiles over four cycles",
    )


def plot_velocity_stage_starts_1d(
    x_values,
    velocity_values,
    figures_directory,
):
    """
    Plots the first saved velocity profile of each
    operating stage in the four cycles.
    """

    days_by_regime = {
        "injection": [1, 90, 180, 270],
        "stop": [30, 120, 210, 300],
        "production": [60, 150, 240, 330],
    }

    _plot_velocity_days_by_regime(
        x_values=x_values,
        velocity_values=velocity_values,
        days_by_regime=days_by_regime,
        figures_directory=figures_directory,
        filename="cyclic-dimensionless-velocity-stage-starts-1d.png",
        title="Dimensionless Darcy velocity at the beginning of each stage",
    )
