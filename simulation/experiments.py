import pandas as pd
from pathlib import Path

from simulation.simulator import simulate_market
from simulation.metrics import calculate_metrics


def compare_strategies():
    """
    Compares investor strategies under identical
    market conditions and private information.
    """

    strategies = [
        "independent",
        "bayesian",
        "herd"
    ]

    # keeping market conditions constant
    fundamental_value = 80
    signals = [1, 1, -1, -1, -1]
    p = 0.7
    alpha = 0.5

    # storing detailed observations and summary statistics
    all_results = []
    all_summaries = []

    # running a separate market for each investor strategy
    for strategy in strategies:

        data = simulate_market(
            n=len(signals),
            p=p,
            strategy=strategy,
            alpha=alpha,
            fundamental_value=fundamental_value,
            signals=signals
        )

        # storing investor-level observations
        all_results.append(data)

        # calculating market-level summary statistics
        summary = calculate_metrics(data)

        all_summaries.append(summary)

    # combining investor-level observations
    results = pd.concat(
        all_results,
        ignore_index=True
    )

    # converting summary statistics into a dataframe
    summaries = pd.DataFrame(all_summaries)

    return results, summaries


def test_asymmetric_information():
    """
    Tests whether better-informed investors can
    disrupt existing information cascades and
    restore information aggregation.
    """

    # keeping fundamental value and private signals
    # constant across both markets
    fundamental_value = 80
    signals = [1, 1, -1, -1, -1]

    p = 0.7
    informed_accuracy = 0.9

    # specifying individual signal accuracies
    # for both experimental scenarios
    scenarios = {
        "homogeneous": [0.7, 0.7, 0.7, 0.7, 0.7],
        "asymmetric": [0.7, 0.7, 0.7, 0.9, 0.7]
    }

    # storing detailed observations and summary statistics
    all_results = []
    all_summaries = []

    # running a separate market for each scenario
    for scenario, accuracies in scenarios.items():

        # keeping all market conditions constant
        # except the fourth investor's signal accuracy
        data = simulate_market(
            n=len(signals),
            p=p,
            strategy="bayesian",
            fundamental_value=fundamental_value,
            signals=signals,
            informed_accuracy=informed_accuracy,
            accuracies=accuracies
        )

        # identifying the experimental scenario
        data["scenario"] = scenario

        # storing investor-level observations
        all_results.append(data)

        # calculating market-level summary statistics
        summary = calculate_metrics(data)

        # identifying the scenario in the summary statistics
        summary["scenario"] = scenario

        all_summaries.append(summary)

    # combining investor-level observations
    results = pd.concat(
        all_results,
        ignore_index=True
    )

    # converting summary statistics into a dataframe
    summaries = pd.DataFrame(all_summaries)

    return results, summaries


if __name__ == "__main__":

    # creating the results directory if it does not exist
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # experiment 1: comparing investor strategies
    # --------------------------------------------------

    results, summaries = compare_strategies()

    # saving detailed investor-level observations
    results.to_csv(
        results_dir / "strategy_comparison.csv",
        index=False
    )

    # saving market-level summary statistics
    summaries.to_csv(
        results_dir / "strategy_comparison_summary.csv",
        index=False
    )

    # displaying selected summary statistics
    columns = [
        "strategy",
        "private_signal_accuracy",
        "decision_accuracy",
        "accuracy_improvement",
        "first_cascade",
        "cascade_rate",
        "information_revelation_rate",
        "total_profit_loss",
        "final_public_belief"
    ]

    print("\nComparison of Investor Strategies:\n")

    print(
        summaries[columns].round(4).to_string(index=False)
    )

    print("\nStrategy comparison results saved successfully.")

    # --------------------------------------------------
    # experiment 2: asymmetric information
    # --------------------------------------------------

    asymmetric_results, asymmetric_summary = (
        test_asymmetric_information()
    )

    # saving detailed investor-level observations
    asymmetric_results.to_csv(
        results_dir / "asymmetric_information.csv",
        index=False
    )

    # saving market-level summary statistics
    asymmetric_summary.to_csv(
        results_dir / "asymmetric_information_summary.csv",
        index=False
    )

    # selecting relevant investor-level observations
    investor_columns = [
        "scenario",
        "investor_id",
        "signal_accuracy",
        "informed",
        "private_signal",
        "public_belief",
        "investor_belief",
        "estimated_value",
        "action",
        "cascade",
        "correct_decision",
        "public_belief_after"
    ]

    print("\nTesting Asymmetric Information:\n")

    print(
        asymmetric_results[investor_columns]
        .round(4)
        .to_string(index=False)
    )

    # displaying selected summary statistics
    summary_columns = [
        "scenario",
        "num_informed",
        "informed_proportion",
        "signal_accuracy",
        "private_signal_accuracy",
        "decision_accuracy",
        "regular_decision_accuracy",
        "informed_decision_accuracy",
        "cascade_rate",
        "incorrect_cascade_rate",
        "information_revelation_rate",
        "total_profit_loss",
        "final_public_belief",
        "belief_in_true_state"
    ]

    print("\nAsymmetric Information Summary:\n")

    print(
        asymmetric_summary[summary_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nAsymmetric information results saved successfully.")