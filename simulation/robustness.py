import numpy as np
import pandas as pd
from pathlib import Path

from simulation.monte_carlo import (
    run_monte_carlo,
    summarize_results
)

from analysis.risk_analysis import analyze_risk


STRATEGIES = [
    "independent",
    "bayesian",
    "herd"
]


def test_signal_quality(num_simulations):
    """
    Examines whether market outcomes are sensitive
    to the reliability of private information.
    """

    all_results = []

    signal_accuracies = [
        0.55,
        0.60,
        0.70,
        0.80,
        0.90
    ]

    for p in signal_accuracies:

        for strategy in STRATEGIES:

            print(
                f"Signal quality: p={p}, strategy={strategy}",
                flush=True
            )

            results = run_monte_carlo(
                experiment="signal_quality",
                configuration=f"{strategy}_p_{p:g}",
                num_simulations=num_simulations,
                strategy=strategy,
                p=p
            )

            # identifying the parameter being varied
            results["parameter_value"] = p

            all_results.append(results)

    return pd.concat(
        all_results,
        ignore_index=True
    )


def test_trading_threshold(num_simulations):
    """
    Examines whether market outcomes are sensitive
    to investors' minimum required returns.
    """

    all_results = []

    thresholds = [
        0,
        0.01,
        0.02,
        0.03,
        0.05
    ]

    for threshold in thresholds:

        for strategy in STRATEGIES:

            print(
                f"Trading threshold: {threshold}, strategy={strategy}",
                flush=True
            )

            results = run_monte_carlo(
                experiment="trading_threshold",
                configuration=f"{strategy}_threshold_{threshold:g}",
                num_simulations=num_simulations,
                strategy=strategy,
                threshold=threshold
            )

            # identifying the parameter being varied
            results["parameter_value"] = threshold

            all_results.append(results)

    return pd.concat(
        all_results,
        ignore_index=True
    )


def test_market_size(num_simulations):
    """
    Examines whether market outcomes depend
    on the number of sequential investors.
    """

    all_results = []

    market_sizes = [
        25,
        50,
        100,
        200,
        500
    ]

    for n in market_sizes:

        for strategy in STRATEGIES:

            print(
                f"Market size: n={n}, strategy={strategy}",
                flush=True
            )

            results = run_monte_carlo(
                experiment="market_size",
                configuration=f"{strategy}_n_{n}",
                num_simulations=num_simulations,
                strategy=strategy,
                n=n
            )

            # identifying the parameter being varied
            results["parameter_value"] = n

            all_results.append(results)

    return pd.concat(
        all_results,
        ignore_index=True
    )


def test_information_heterogeneity(num_simulations):
    """
    Examines the effect of heterogeneous information
    while keeping average signal accuracy constant.
    """

    all_results = []

    configurations = {

        "homogeneous": {
            "p": 0.70,
            "informed_accuracy": 0.90,
            "informed_proportion": 0
        },

        "heterogeneous_a": {
            "p": 0.65,
            "informed_accuracy": 0.90,
            "informed_proportion": 0.20
        },

        "heterogeneous_b": {
            "p": 0.60,
            "informed_accuracy": 0.85,
            "informed_proportion": 0.40
        },

        "heterogeneous_c": {
            "p": 0.55,
            "informed_accuracy": 0.85,
            "informed_proportion": 0.50
        }
    }

    for configuration, parameters in configurations.items():

        p = parameters["p"]

        informed_accuracy = parameters["informed_accuracy"]

        informed_proportion = parameters["informed_proportion"]

        # calculating average information quality
        average_accuracy = (
            (1 - informed_proportion) * p +
            informed_proportion * informed_accuracy
        )

        # making sure average information quality
        # remains constant across configurations
        if not np.isclose(average_accuracy, 0.70):

            raise ValueError(
                f"Average accuracy is not 0.70 for {configuration}"
            )

        # calculating dispersion in information quality
        accuracy_variance = (
            (1 - informed_proportion) *
            (p - average_accuracy) ** 2
            +
            informed_proportion *
            (informed_accuracy - average_accuracy) ** 2
        )

        accuracy_std = np.sqrt(accuracy_variance)

        print(
            f"Information heterogeneity: {configuration}",
            flush=True
        )

        results = run_monte_carlo(
            experiment="information_heterogeneity",
            configuration=configuration,
            num_simulations=num_simulations,
            strategy="bayesian",
            p=p,
            informed_accuracy=informed_accuracy,
            informed_proportion=informed_proportion
        )

        # storing the theoretical average and dispersion
        # of private signal accuracies
        results["average_information_quality"] = average_accuracy

        results["information_quality_std"] = accuracy_std

        results["parameter_value"] = accuracy_std

        # checking the realized composition of investors
        if not np.allclose(
            results["signal_accuracy"],
            0.70
        ):

            raise ValueError(
                f"Investor accuracies do not average to 0.70 "
                f"for {configuration}"
            )

        all_results.append(results)

    return pd.concat(
        all_results,
        ignore_index=True
    )


def create_comparison_table(results):
    """
    Creates a simplified comparison table containing
    key market performance metrics.
    """

    metrics = [
        "signal_accuracy",
        "private_signal_accuracy",
        "decision_accuracy",
        "regular_decision_accuracy",
        "trade_accuracy",
        "hold_rate",
        "cascade_rate",
        "incorrect_cascade_rate",
        "information_revelation_rate",
        "mean_absolute_mispricing",
        "final_mispricing",
        "volatility",
        "total_profit_loss",
        "average_profit_loss",
        "belief_in_true_state"
    ]

    comparison = (
        results.groupby(
            [
                "experiment",
                "configuration",
                "strategy",
                "parameter_value"
            ],
            sort=False
        )[metrics]
        .mean()
        .reset_index()
    )

    return comparison


def run_robustness_experiments(num_simulations=500):
    """
    Conducts all four robustness experiments
    and calculates aggregate statistics.
    """

    # running robustness experiments
    signal_results = test_signal_quality(
        num_simulations
    )

    threshold_results = test_trading_threshold(
        num_simulations
    )

    size_results = test_market_size(
        num_simulations
    )

    heterogeneity_results = test_information_heterogeneity(
        num_simulations
    )

    # combining all simulated markets
    results = pd.concat(
        [
            signal_results,
            threshold_results,
            size_results,
            heterogeneity_results
        ],
        ignore_index=True
    )

    # calculating means, standard deviations,
    # and confidence intervals
    summaries = summarize_results(results)

    # creating a simplified comparison table
    comparison = create_comparison_table(results)

    # calculating pricing and financial downside risk
    risk_results = analyze_risk(results)

    return results, summaries, comparison, risk_results


if __name__ == "__main__":

    # initially running a small number of simulations
    # to test all robustness experiments
    NUM_SIMULATIONS = 500

    (
        results,
        summaries,
        comparison,
        risk_results
    ) = run_robustness_experiments(
        num_simulations=NUM_SIMULATIONS
    )

    # creating the robustness results directory
    results_dir = Path("results/robustness")
    results_dir.mkdir(parents=True, exist_ok=True)

    # saving market-level observations
    results.to_csv(
        results_dir / "robustness_results.csv",
        index=False
    )

    # saving aggregate summary statistics
    summaries.to_csv(
        results_dir / "robustness_summary.csv",
        index=False
    )

    # saving simplified comparison statistics
    comparison.to_csv(
        results_dir / "robustness_comparison.csv",
        index=False
    )

    # saving financial and pricing risk statistics
    risk_results.to_csv(
        results_dir / "robustness_risk.csv",
        index=False
    )

    # saving comparison results separately
    # for each robustness experiment
    for experiment, group in comparison.groupby("experiment"):

        group.to_csv(
            results_dir / f"{experiment}_comparison.csv",
            index=False
        )

    # selecting key metrics for terminal output
    display_columns = [
        "configuration",
        "signal_accuracy",
        "decision_accuracy",
        "trade_accuracy",
        "cascade_rate",
        "incorrect_cascade_rate",
        "information_revelation_rate",
        "mean_absolute_mispricing",
        "final_mispricing"
    ]

    # displaying results from each experiment
    for experiment, group in comparison.groupby(
        "experiment",
        sort=False
    ):

        print(f"\n{experiment.upper()}:\n")

        print(
            group[display_columns]
            .round(4)
            .to_string(index=False)
        )

    print(
        "\nExperimental configurations:",
        len(comparison)
    )

    print(
        "Total simulated markets:",
        len(results)
    )

    print(
        "Total investor decisions:",
        results["num_investors"].sum()
    )

    print("\nRobustness analysis results saved successfully.")