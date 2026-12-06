import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.ticker import PercentFormatter
from pathlib import Path

from analysis.simulation_visualization import (
    configure_style,
    COLORS,
    LINE_STYLES,
    MARKERS,
    INK,
    legend_above
)


# defining input and output directories
RESULTS_DIR = Path("results/robustness")
FIGURES_DIR = Path("results/figures/robustness")


STRATEGIES = [
    "independent",
    "bayesian",
    "herd"
]


STRATEGY_LABELS = [
    "Independent",
    "Bayesian",
    "Herd"
]


HETEROGENEITY_CONFIGURATIONS = [
    "homogeneous",
    "heterogeneous_a",
    "heterogeneous_b",
    "heterogeneous_c"
]


HETEROGENEITY_LABELS = [
    "Homogeneous",
    "Heterogeneous A",
    "Heterogeneous B",
    "Heterogeneous C"
]


def load_results():
    """
    Loads comparison statistics and risk metrics
    from the robustness experiments.
    """

    comparison = pd.read_csv(
        RESULTS_DIR / "robustness_comparison.csv"
    )

    risk = pd.read_csv(
        RESULTS_DIR / "robustness_risk.csv"
    )

    results = pd.read_csv(
        RESULTS_DIR / "robustness_results.csv"
    )

    return comparison, risk, results


def save_figure(fig, filename):
    """
    Saves figures in high-resolution PNG
    and scalable SVG formats.
    """

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / f"{filename}.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURES_DIR / f"{filename}.svg",
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {filename}")


def plot_strategy_sensitivity(
    comparison,
    experiment,
    metric,
    title,
    xlabel,
    ylabel,
    filename,
    percentage_x=False,
    baseline=None
):
    """
    Compares investor strategies under alternative
    model assumptions.
    """

    data = comparison[
        comparison["experiment"] == experiment
    ]

    fig, ax = plt.subplots(figsize=(10, 5.8))

    # plotting each investor strategy separately
    for i, strategy in enumerate(STRATEGIES):

        strategy_data = data[
            data["strategy"] == strategy
        ].sort_values("parameter_value")

        ax.plot(
            strategy_data["parameter_value"],
            strategy_data[metric],
            color=COLORS[i],
            linestyle=LINE_STYLES[i],
            marker=MARKERS[i],
            markerfacecolor="white",
            markeredgewidth=1.6,
            markersize=7,
            linewidth=2.3,
            label=STRATEGY_LABELS[i]
        )

    # retrieving the tested parameter values
    parameter_values = sorted(
        data["parameter_value"].unique()
    )

    ax.set_xticks(parameter_values)

    # displaying the baseline parameter
    if baseline is not None:

        ax.axvline(
            baseline,
            color="#84909E",
            linestyle=":",
            linewidth=1.3,
            label="Baseline"
        )

    # formatting the horizontal axis
    if percentage_x:

        ax.xaxis.set_major_formatter(
            PercentFormatter(
                xmax=1,
                decimals=0
            )
        )

    else:

        ax.set_xticklabels(
            [f"{value:g}" for value in parameter_values]
        )

    # formatting the vertical axis
    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=1)
    )

    ax.set_ylim(bottom=0)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    ax.margins(x=0.06)

    ax.grid(
        axis="y",
        alpha=0.8
    )

    legend_above(
        ax,
        columns=4 if baseline is not None else 3
    )

    save_figure(
        fig,
        filename
    )


"""
experiment R1: signal quality
"""


def plot_signal_quality(comparison):

    plot_strategy_sensitivity(
        comparison=comparison,
        experiment="signal_quality",
        metric="final_mispricing",
        title="Signal Quality and Pricing Efficiency",
        xlabel="Private signal accuracy",
        ylabel="Mean final absolute mispricing",
        filename="signal_quality_sensitivity",
        percentage_x=True,
        baseline=0.70
    )


"""
experiment R2: trading threshold
"""


def plot_trading_threshold(comparison):

    plot_strategy_sensitivity(
        comparison=comparison,
        experiment="trading_threshold",
        metric="final_mispricing",
        title="Trading Threshold and Pricing Efficiency",
        xlabel="Trading threshold (τ)",
        ylabel="Mean final absolute mispricing",
        filename="trading_threshold_sensitivity",
        percentage_x=True,
        baseline=0.02
    )


"""
experiment R3: market size
"""


def plot_market_size(comparison):

    plot_strategy_sensitivity(
        comparison=comparison,
        experiment="market_size",
        metric="final_mispricing",
        title="Market Size and Pricing Efficiency",
        xlabel="Number of investors",
        ylabel="Mean final absolute mispricing",
        filename="market_size_sensitivity",
        percentage_x=False,
        baseline=100
    )


"""
experiment R4: information heterogeneity
"""


def select_heterogeneity(data):
    """
    Selects information heterogeneity results
    in the intended configuration order.
    """

    subset = data[
        data["experiment"]
        == "information_heterogeneity"
    ]

    return (
        subset
        .set_index("configuration")
        .loc[HETEROGENEITY_CONFIGURATIONS]
        .reset_index()
    )


def plot_heterogeneity_accuracy(comparison):
    """
    Compares overall and regular investor accuracy
    while holding average signal accuracy constant.
    """

    data = select_heterogeneity(comparison)

    fig, ax = plt.subplots(figsize=(10, 5.8))

    x = np.arange(len(data))

    width = 0.34

    metrics = [
        "decision_accuracy",
        "regular_decision_accuracy"
    ]

    labels = [
        "Overall investor accuracy",
        "Regular investor accuracy"
    ]

    for i, metric in enumerate(metrics):

        offset = (i - 0.5) * width

        bars = ax.bar(
            x + offset,
            data[metric],
            width=width,
            color=COLORS[i],
            edgecolor="white",
            linewidth=0.6,
            label=labels[i]
        )

        # displaying percentage values above bars
        ax.bar_label(
            bars,
            labels=[
                f"{value:.1%}"
                for value in data[metric]
            ],
            padding=4,
            fontsize=10
        )

    # displaying dispersion in assigned signal accuracy
    tick_labels = [
        f"{label}\nSD = {std * 100:.2f} pp"
        for label, std in zip(
            HETEROGENEITY_LABELS,
            data["parameter_value"]
        )
    ]

    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels)

    ax.set_title(
        "Information Heterogeneity and Decision Accuracy"
    )

    ax.set_xlabel(
        "Information configuration (mean signal accuracy = 70%)"
    )

    ax.set_ylabel("Decision accuracy")

    # retaining a zero baseline for bar charts
    ax.set_ylim(0, 1.08)

    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=1)
    )

    ax.grid(
        axis="y",
        alpha=0.8
    )

    legend_above(ax, columns=2)

    save_figure(
        fig,
        "heterogeneity_accuracy"
    )


def plot_heterogeneity_risk(risk, comparison):
    """
    Compares average and extreme pricing errors
    under constant average information quality.
    """

    data = select_heterogeneity(risk)

    configuration_data = select_heterogeneity(
        comparison
    )

    fig, ax = plt.subplots(figsize=(10, 5.8))

    x = np.arange(len(data))

    width = 0.24

    metrics = [
        "mean_final_mispricing",
        "mispricing_p95",
        "mispricing_es95"
    ]

    labels = [
        "Mean final mispricing",
        "95th percentile",
        "Mispricing expected shortfall"
    ]

    for i, metric in enumerate(metrics):

        offset = (i - 1) * width

        bars = ax.bar(
            x + offset,
            data[metric],
            width=width,
            color=COLORS[i],
            edgecolor="white",
            linewidth=0.6,
            label=labels[i]
        )

        ax.bar_label(
            bars,
            labels=[
                f"{value:.1%}"
                for value in data[metric]
            ],
            padding=4,
            fontsize=9
        )

    tick_labels = [
        f"{label}\nSD = {std * 100:.2f} pp"
        for label, std in zip(
            HETEROGENEITY_LABELS,
            configuration_data["parameter_value"]
        )
    ]

    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels)

    ax.set_title(
        "Information Heterogeneity and Pricing Risk"
    )

    ax.set_xlabel(
        "Information configuration (mean signal accuracy = 70%)"
    )

    ax.set_ylabel("Final absolute mispricing")

    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=1)
    )

    ax.set_ylim(
        0,
        data[metrics].max().max() * 1.20
    )

    ax.grid(
        axis="y",
        alpha=0.8
    )

    legend_above(ax, columns=3)

    save_figure(
        fig,
        "heterogeneity_pricing_risk"
    )


def plot_heterogeneity_cascades(comparison):
    """
    Examines whether heterogeneous information
    reduces incorrect cascade participation.
    """

    data = select_heterogeneity(comparison)

    fig, ax = plt.subplots(figsize=(10, 5.8))

    x = np.arange(len(data))

    bars = ax.bar(
        x,
        data["incorrect_cascade_rate"],
        width=0.55,
        color=COLORS[0],
        edgecolor="white",
        linewidth=0.6
    )

    # displaying incorrect cascade participation rates
    ax.bar_label(
        bars,
        labels=[
            f"{value:.2%}"
            for value in data["incorrect_cascade_rate"]
        ],
        padding=5,
        fontsize=11
    )

    tick_labels = [
        f"{label}\nSD = {std * 100:.2f} pp"
        for label, std in zip(
            HETEROGENEITY_LABELS,
            data["parameter_value"]
        )
    ]

    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels)

    ax.set_title(
        "Information Heterogeneity and Incorrect Cascades"
    )

    ax.set_xlabel(
        "Information configuration (mean signal accuracy = 70%)"
    )

    ax.set_ylabel(
        "Incorrect cascade participation rate"
    )

    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=1)
    )

    ax.set_ylim(
        0,
        max(
            data["incorrect_cascade_rate"].max() * 1.25,
            0.01
        )
    )

    ax.grid(
        axis="y",
        alpha=0.8
    )

    save_figure(
        fig,
        "heterogeneity_incorrect_cascades"
    )


if __name__ == "__main__":

    # applying the same graphical style
    # as the main simulation visualizations
    configure_style()

    # loading robustness results
    comparison, risk, results = load_results()

    # generating sensitivity analysis figures
    plot_signal_quality(comparison)

    plot_trading_threshold(comparison)

    plot_market_size(comparison)

    # generating information heterogeneity figures
    plot_heterogeneity_accuracy(comparison)

    plot_heterogeneity_risk(
        risk,
        comparison
    )

    plot_heterogeneity_cascades(comparison)

    print(
        "\nAll robustness figures saved successfully."
    )

    print(
        "Output directory:",
        FIGURES_DIR
    )