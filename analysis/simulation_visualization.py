import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter, FuncFormatter
from matplotlib.lines import Line2D
from pathlib import Path


# defining input and output directories
RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures" / "simulation"

# using a consistent colorblind-friendly palette
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#8064A2"]
LINE_STYLES = ["-", "--", "-.", ":", "-"]
MARKERS = ["o", "s", "^", "D", "P"]
INK = "#25354A"


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.titlepad": 15,
        "axes.labelsize": 11,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#AAB5C2",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.prop_cycle": plt.cycler(color=COLORS),
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "legend.fontsize": 10,
        "legend.frameon": False,
        "grid.color": "#DCE3EB",
        "grid.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none"
    })


def format_parameter_axis(ax, x, xlabel):
    # preserving actual numeric spacing between parameter values
    ax.set_xticks(x)
    if xlabel == "Price impact (λ)":
        ax.set_xticklabels([f"{v:g}" for v in x], rotation=45, ha="right")
    elif xlabel == "Proportion of better-informed investors":
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    else:
        ax.set_xticklabels([f"{v:g}" for v in x])
    ax.margins(x=0.06)


def format_dollars(ax):
    ax.yaxis.set_major_formatter(FuncFormatter(
        lambda value, _: f"-${abs(value):,.0f}" if value < 0 else f"${value:,.0f}"
    ))


def legend_above(ax, columns=2):
    # keeping the legend outside the data region
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.02),
              ncol=columns, borderaxespad=0, frameon=False)
    ax.title.set_y(1.16 if columns > 1 else 1.25)



def load_results():
    """
    Loads datasets from the simulation,
    statistical analysis, and risk analysis.
    """

    results = pd.read_csv(
        RESULTS_DIR / "monte_carlo/monte_carlo_results.csv"
    )

    comparison = pd.read_csv(
        RESULTS_DIR / "monte_carlo/monte_carlo_comparison.csv"
    )

    risk = pd.read_csv(
        RESULTS_DIR / "risk_analysis/risk_summary.csv"
    )

    statistical = pd.read_csv(
        RESULTS_DIR / "statistical_analysis/paired_comparisons.csv"
    )

    price_feedback = pd.read_csv(
        RESULTS_DIR / "price_feedback.csv"
    )

    return results, comparison, risk, statistical, price_feedback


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


def select_experiment(data, experiment, configurations):
    """
    Selects an experiment and arranges its
    configurations in the specified order.
    """

    subset = data[
        data["experiment"] == experiment
    ]

    return (
        subset
        .set_index("configuration")
        .loc[configurations]
        .reset_index()
    )


def plot_grouped_bars(
    data,
    labels,
    metrics,
    metric_labels,
    title,
    ylabel,
    filename,
    percentage=True
):
    """
    Creates grouped bar charts for comparing
    multiple performance metrics.
    """

    fig, ax = plt.subplots(figsize=(10, 5.8))

    x = np.arange(len(labels))

    width = 0.75 / len(metrics)

    for i, metric in enumerate(metrics):

        offset = (
            i - (len(metrics) - 1) / 2
        ) * width

        bars = ax.bar(
            x + offset,
            data[metric],
            width=width,
            label=metric_labels[i],
            color=COLORS[i],
            edgecolor="white",
            linewidth=0.6
        )
        ax.bar_label(bars, labels=[f"{v:.1%}" if percentage else f"${v:,.0f}"
                                  for v in data[metric]], padding=4, fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_title(title)
    ax.set_ylabel(ylabel)

    if percentage:
        ax.yaxis.set_major_formatter(
            PercentFormatter(xmax=1)
        )

    else:
        ax.yaxis.set_major_formatter(
            StrMethodFormatter("${x:,.0f}")
        )

    if filename == "strategy_accuracy":
        ax.set_ylim(0, 1.0)
    else:
        ax.margins(y=0.16)
    legend_above(ax)

    ax.grid(
        axis="y",
        alpha=0.25
    )

    ax.set_axisbelow(True)

    save_figure(fig, filename)


def plot_lines(
    data,
    x,
    metrics,
    metric_labels,
    title,
    xlabel,
    ylabel,
    filename,
    percentage=True
):
    """
    Creates line graphs for sensitivity
    and comparative analyses.
    """

    fig, ax = plt.subplots(figsize=(10, 5.8))

    for i, metric in enumerate(metrics):

        ax.plot(
            x,
            data[metric],
            marker=MARKERS[i],
            linestyle=LINE_STYLES[i],
            color=COLORS[i],
            markerfacecolor="white",
            markeredgewidth=1.6,
            markersize=6,
            linewidth=2.2,
            label=metric_labels[i]
        )

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    format_parameter_axis(ax, x, xlabel)

    if percentage:
        ax.yaxis.set_major_formatter(
            PercentFormatter(xmax=1)
        )

    else:
        ax.yaxis.set_major_formatter(
            StrMethodFormatter("${x:,.0f}")
        )

    if not percentage:
        format_dollars(ax)
        ax.axhline(0, color=INK, linestyle=":", linewidth=1.1)
    elif ylabel == "Proportion of investors":
        ax.set_ylim(0, 1.04)
    elif ylabel == "Decision accuracy":
        ax.set_ylim(0.75, 1.01)
    else:
        ax.set_ylim(bottom=0)
    legend_above(ax, columns=min(3, len(metrics)))

    ax.grid(axis="y", alpha=0.8)

    save_figure(fig, filename)


"""
experiment A: investor strategies
"""



def plot_strategy_comparison(comparison):

    data = select_experiment(
        comparison,
        "strategy_comparison",
        ["independent", "bayesian", "herd"]
    )

    labels = [
        "Independent",
        "Bayesian",
        "Herd"
    ]

    # comparing decision and trade accuracy
    plot_grouped_bars(
        data=data,
        labels=labels,
        metrics=[
            "decision_accuracy",
            "trade_accuracy"
        ],
        metric_labels=[
            "Decision accuracy",
            "Trade accuracy"
        ],
        title="Investor Strategy and Trading Performance",
        ylabel="Accuracy",
        filename="strategy_accuracy"
    )

    # comparing pricing efficiency
    plot_grouped_bars(
        data=data,
        labels=labels,
        metrics=[
            "mean_absolute_mispricing",
            "final_mispricing"
        ],
        metric_labels=[
            "Mean absolute mispricing",
            "Final absolute mispricing"
        ],
        title="Investor Strategy and Pricing Efficiency",
        ylabel="Absolute mispricing",
        filename="strategy_mispricing"
    )


""" 
experiment B: social influence

"""



def plot_social_influence(comparison, risk):

    configurations = [
        "alpha_0",
        "alpha_0.25",
        "alpha_0.5",
        "alpha_0.75",
        "alpha_1"
    ]

    alpha_values = [
        0,
        0.25,
        0.5,
        0.75,
        1
    ]

    data = select_experiment(
        comparison,
        "social_influence",
        configurations
    )

    risk_data = select_experiment(
        risk,
        "social_influence",
        configurations
    )

    # comparing cascades and information revelation
    plot_lines(
        data=data,
        x=alpha_values,
        metrics=[
            "cascade_rate",
            "incorrect_cascade_rate",
            "information_revelation_rate"
        ],
        metric_labels=[
            "Cascade participation",
            "Incorrect cascade participation",
            "Information revelation"
        ],
        title="Social Influence and Information Aggregation",
        xlabel="Social influence (α)",
        ylabel="Proportion of investors",
        filename="social_influence_cascades"
    )

    # comparing aggregate profitability and financial risk
    # converting profit to loss so all metrics have
    # the same directional interpretation
    risk_data = risk_data.copy()

    risk_data["mean_loss"] = (
        -risk_data["mean_profit_loss"]
    )

    plot_lines(
        data=risk_data,
        x=alpha_values,
        metrics=[
            "mean_loss",
            "var_95",
            "es_95"
        ],
        metric_labels=[
            "Mean aggregate loss",
            "95% Value at Risk",
            "95% Expected Shortfall"
        ],
        title="Social Influence and Financial Downside Risk",
        xlabel="Social influence (α)",
        ylabel="Aggregate investor loss ($)",
        filename="social_influence_financial_risk",
        percentage=False
    )


def plot_mispricing_distributions(results):
    """
    Compares the distribution of final mispricing
    under different levels of social influence.
    """

    configurations = [
        "alpha_0",
        "alpha_0.25",
        "alpha_0.5",
        "alpha_0.75",
        "alpha_1"
    ]

    labels = [
        "0",
        "0.25",
        "0.5",
        "0.75",
        "1"
    ]

    data = results[
        results["experiment"] == "social_influence"
    ]

    fig, ax = plt.subplots(figsize=(10, 5.8))

    # constructing empirical cumulative distributions
    endpoint = data["final_mispricing"].max() * 1.04

    for i, (configuration, label) in enumerate(zip(configurations, labels)):

        values = np.sort(
            data.loc[
                data["configuration"] == configuration,
                "final_mispricing"
            ].dropna().to_numpy()
        )

        probabilities = (
            np.arange(1, len(values) + 1)
            / len(values)
        )

        # starting the empirical distribution at zero
        if len(values) == 0:
            continue
        values = np.r_[0, values, endpoint]
        probabilities = np.r_[0, probabilities, 1]

        ax.step(
            values,
            probabilities,
            where="post",
            linewidth=2.2,
            color=COLORS[i],
            linestyle=LINE_STYLES[i],
            label=f"α = {label}"
        )

    ax.set_title(
        "Distribution of Final Mispricing by Social Influence"
    )

    ax.set_xlabel("Final absolute mispricing")
    ax.set_ylabel("Cumulative probability")

    ax.xaxis.set_major_formatter(
        PercentFormatter(xmax=1)
    )

    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=1)
    )

    ax.set_xlim(0, endpoint)
    ax.set_ylim(0, 1.04)
    legend_above(ax, columns=5)
    ax.grid(axis="both", alpha=0.7)

    save_figure(
        fig,
        "social_influence_mispricing_distribution"
    )


""" 
experiment C: asymmetric information

"""


def plot_asymmetric_information(comparison, risk, results):

    configurations = [
        "informed_0",
        "informed_0.1",
        "informed_0.25",
        "informed_0.5",
        "informed_0.75",
        "informed_1"
    ]

    proportions = [
        0,
        0.1,
        0.25,
        0.5,
        0.75,
        1
    ]

    risk_data = select_experiment(
        risk,
        "asymmetric_information",
        configurations
    )

    # calculating overall and group-specific
    # decision accuracy from market-level observations
    accuracy_data = (
        results[
            results["experiment"]
            == "asymmetric_information"
        ]
        .groupby("configuration")[
            [
                "decision_accuracy",
                "regular_decision_accuracy",
                "informed_decision_accuracy"
            ]
        ]
        .mean()
        .reindex(configurations)
    )

    # comparing accuracy across investor groups
    plot_lines(
        data=accuracy_data,
        x=proportions,
        metrics=[
            "decision_accuracy",
            "regular_decision_accuracy",
            "informed_decision_accuracy"
        ],
        metric_labels=[
            "Overall accuracy",
            "Regular investor accuracy",
            "Informed investor accuracy"
        ],
        title="Information Quality and Collective Decision-Making",
        xlabel="Proportion of better-informed investors",
        ylabel="Decision accuracy",
        filename="asymmetric_information_accuracy"
    )

    # comparing pricing efficiency and tail risk
    plot_lines(
        data=risk_data,
        x=proportions,
        metrics=[
            "mean_final_mispricing",
            "mispricing_p95",
            "mispricing_es95"
        ],
        metric_labels=[
            "Mean final mispricing",
            "95th percentile",
            "Mispricing expected shortfall"
        ],
        title="Better-Informed Investors and Pricing Risk",
        xlabel="Proportion of better-informed investors",
        ylabel="Absolute mispricing",
        filename="asymmetric_information_risk"
    )


""" 
experiment D: market liquidity

"""


def plot_market_liquidity(comparison, risk):

    configurations = [
        "price_impact_0",
        "price_impact_0.001",
        "price_impact_0.005",
        "price_impact_0.01",
        "price_impact_0.02"
    ]

    price_impacts = [
        0,
        0.001,
        0.005,
        0.01,
        0.02
    ]

    data = select_experiment(
        comparison,
        "market_liquidity",
        configurations
    )

    risk_data = select_experiment(
        risk,
        "market_liquidity",
        configurations
    )

    # comparing cascade participation
    plot_lines(
        data=data,
        x=price_impacts,
        metrics=[
            "cascade_rate",
            "incorrect_cascade_rate",
            "information_revelation_rate"
        ],
        metric_labels=[
            "Cascade participation",
            "Incorrect cascade participation",
            "Information revelation"
        ],
        title="Price Feedback and Information Cascades",
        xlabel="Price impact (λ)",
        ylabel="Proportion of investors",
        filename="liquidity_cascades"
    )

    # comparing price deviations
    plot_lines(
        data=data,
        x=price_impacts,
        metrics=[
            "mean_absolute_mispricing",
            "final_mispricing"
        ],
        metric_labels=[
            "Mean absolute mispricing",
            "Final absolute mispricing"
        ],
        title="Price Impact and Pricing Efficiency",
        xlabel="Price impact (λ)",
        ylabel="Absolute mispricing",
        filename="liquidity_mispricing"
    )

    # examining volatility and trading participation
    fig, ax = plt.subplots(figsize=(10, 5.8))

    ax.plot(
        price_impacts,
        risk_data["mean_volatility"],
        marker="o",
        linewidth=2
    )

    ax.set_title(
        "Price Impact and Return Volatility"
    )

    ax.set_xlabel("Price impact (λ)")
    ax.set_ylabel("Volatility per investor decision")

    format_parameter_axis(ax, price_impacts, "Price impact (λ)")
    ax.set_ylim(bottom=0)

    ax.yaxis.set_major_formatter(
        PercentFormatter(xmax=1)
    )

    ax.grid(alpha=0.25)

    save_figure(
        fig,
        "liquidity_volatility"
    )

    # examining financial tail risk
    plot_lines(
        data=risk_data,
        x=price_impacts,
        metrics=[
            "var_95",
            "es_95"
        ],
        metric_labels=[
            "95% Value at Risk",
            "95% Expected Shortfall"
        ],
        title="Price Impact and Financial Tail Risk",
        xlabel="Price impact (λ)",
        ylabel="Aggregate investor loss ($)",
        filename="liquidity_financial_risk",
        percentage=False
    )

    # examining pricing tail risk
    plot_lines(
        data=risk_data,
        x=price_impacts,
        metrics=[
            "mean_final_mispricing",
            "mispricing_p95",
            "mispricing_es95"
        ],
        metric_labels=[
            "Mean final mispricing",
            "95th percentile",
            "Mispricing expected shortfall"
        ],
        title="Price Impact and Extreme Mispricing",
        xlabel="Price impact (λ)",
        ylabel="Absolute mispricing",
        filename="liquidity_pricing_risk"
    )


"""
statistical inference
"""

def plot_confidence_intervals(statistical):
    """
    Creates a forest plot of selected paired
    differences and 95% confidence intervals.
    """

    selected_comparisons = [

        (
            "strategy_comparison",
            "bayesian",
            "independent",
            "final_mispricing",
            "Bayesian vs. independent: mispricing"
        ),

        (
            "strategy_comparison",
            "bayesian",
            "herd",
            "final_mispricing",
            "Bayesian vs. herd: mispricing"
        ),

        (
            "social_influence",
            "alpha_1",
            "alpha_0",
            "incorrect_cascade_rate",
            "α = 1 vs. 0: incorrect cascades"
        ),

        (
            "asymmetric_information",
            "informed_0.1",
            "informed_0",
            "decision_accuracy",
            "10% vs. 0% informed: decision accuracy"
        ),

        (
            "asymmetric_information",
            "informed_0.1",
            "informed_0",
            "regular_decision_accuracy",
            "10% vs. 0% informed: regular accuracy"
        ),

        (
            "market_liquidity",
            "price_impact_0.01",
            "price_impact_0.005",
            "final_mispricing",
            "λ = 0.01 vs. 0.005: mispricing"
        ),

        (
            "market_liquidity",
            "price_impact_0.02",
            "price_impact_0.01",
            "final_mispricing",
            "λ = 0.02 vs. 0.01: mispricing"
        )
    ]

    rows = []

    for (
        experiment,
        configuration_a,
        configuration_b,
        metric,
        label
    ) in selected_comparisons:

        subset = statistical[
            (statistical["experiment"] == experiment) &
            (statistical["configuration_a"] == configuration_a) &
            (statistical["configuration_b"] == configuration_b) &
            (statistical["metric"] == metric)
        ]

        if len(subset) != 1:
            raise ValueError(
                f"Expected one statistical result for {label}"
            )

        row = subset.iloc[0].copy()

        row["label"] = label

        rows.append(row)

    data = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(11, 6))

    y = np.arange(len(data))

    # plotting paired differences and confidence intervals
    for i, (_, row) in enumerate(data.iterrows()):

        mean = row["difference_pp"]

        lower_error = mean - row["ci_lower_pp"]
        upper_error = row["ci_upper_pp"] - mean

        significant = (
            pd.notna(row["holm_p_value"])
            and row["holm_p_value"] < 0.05
        )

        # distinguishing significant and
        # nonsignificant adjusted results
        marker = "o" if significant else "s"

        ax.errorbar(
            mean,
            i,
            xerr=[
                [lower_error],
                [upper_error]
            ],
            fmt=marker,
            color=COLORS[0] if significant else "#84909E",
            markerfacecolor=COLORS[0] if significant else "white",
            capsize=4,
            markersize=7,
            linewidth=1.8
        )

    ax.axvline(
        0,
        linestyle="--",
        color="#84909E",
        linewidth=1
    )

    ax.set_yticks(y)
    ax.set_yticklabels(data["label"])

    ax.invert_yaxis()

    ax.set_title(
        "Paired Differences Across Experimental Configurations"
    )

    ax.set_xlabel(
        "Mean difference (percentage points)"
    )

    ax.text(
        0,
        -0.16,
        "Intervals: unadjusted 95% CI. "
        "Circle: Holm p < 0.05. "
        "Square: not significant after correction.",
        transform=ax.transAxes,
        fontsize=9
    )

    ax.grid(
        axis="x",
        alpha=0.25
    )

    save_figure(
        fig,
        "paired_confidence_intervals"
    )


"""
controlled price feedback experiment
"""


def plot_price_trajectories(price_feedback):
    """
    Visualizes stock price trajectories in
    the controlled price feedback experiment.
    """

    fig, ax = plt.subplots(figsize=(10, 6))

    grouped = price_feedback.groupby(
        "price_impact",
        sort=True
    )

    for i, (price_impact, group) in enumerate(grouped):

        group = group.sort_values("investor_id")

        # including the initial stock price
        investors = np.insert(
            group["investor_id"].to_numpy(),
            0,
            0
        )

        prices = np.insert(
            group["market_price_after"].to_numpy(),
            0,
            group["initial_price"].iloc[0]
        )

        line, = ax.plot(
            investors,
            prices,
            linewidth=2.3,
            color=COLORS[i],
            linestyle=LINE_STYLES[i],
            label=f"λ = {price_impact:g}"
        )

        # highlighting the first informative hold after a cascade
        prior_cascade = group["cascade"].cummax().shift(1, fill_value=False)
        holds = group[(group["action"] == 0) & group["informative"] & prior_cascade]
        if not holds.empty:
            first = holds.iloc[0]
            ax.scatter(first["investor_id"], first["market_price_after"],
                       color=line.get_color(), edgecolor=INK, s=65, zorder=5)
            ax.annotate(f'{int(first["investor_id"])}',
                        (first["investor_id"], first["market_price_after"]),
                        xytext=(0, 10), textcoords="offset points", ha="center",
                        color=line.get_color(), fontsize=10, fontweight="bold")

    fundamental_value = (
        price_feedback["fundamental_value"].iloc[0]
    )

    # displaying the true fundamental value
    ax.axhline(
        fundamental_value,
        linestyle="--",
        linewidth=1.5,
        color=INK,
        label=f"Fundamental value (${fundamental_value:g})"
    )

    ax.set_title(
        "Price Feedback and Endogenous Cascade Disruption"
    )

    ax.set_xlabel("Investor decision")
    ax.set_ylabel("Stock price ($)")

    ax.yaxis.set_major_formatter(
        StrMethodFormatter("${x:,.0f}")
    )

    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], marker="o", color="none", markerfacecolor="white", markeredgecolor=INK, label="First informative hold"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=False)
    ax.title.set_y(1.19)
    ax.margins(y=0.12)
    ax.grid(alpha=0.7)

    save_figure(
        fig,
        "price_feedback_trajectories"
    )


if __name__ == "__main__":

    # setting consistent graph formatting
    configure_style()

    # loading all analysis datasets
    (
        results,
        comparison,
        risk,
        statistical,
        price_feedback
    ) = load_results()

    # generating figures for each experiment
    plot_strategy_comparison(comparison)

    plot_social_influence(
        comparison,
        risk
    )

    plot_mispricing_distributions(results)

    plot_asymmetric_information(
        comparison,
        risk,
        results
    )

    plot_market_liquidity(
        comparison,
        risk
    )

    # generating statistical inference plot
    plot_confidence_intervals(statistical)

    # generating controlled experiment plot
    plot_price_trajectories(price_feedback)

    print("\nAll simulation figures saved successfully.")

    print("Output directory:", FIGURES_DIR)