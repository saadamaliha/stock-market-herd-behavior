import pandas as pd
from pathlib import Path

from simulation.dynamic_simulator import simulate_dynamic_market
from simulation.metrics import calculate_dynamic_metrics


def test_price_feedback():
    """
    Tests whether price feedback can disrupt
    information cascades under homogeneous information.
    """

    # keeping market conditions constant
    n = 50
    fundamental_value = 80
    p = 0.7
    threshold = 0.02

    # assigning incorrect information to the first
    # two investors and correct information to the rest
    signals = [1, 1] + [-1] * (n - 2)

    # varying price impact to represent
    # different levels of market liquidity
    price_impacts = [
        0,
        0.001,
        0.005,
        0.01,
        0.02
    ]

    # storing investor-level observations
    # and market-level summary statistics
    all_results = []
    all_summaries = []

    # running a separate market for each
    # level of price impact
    for price_impact in price_impacts:

        data = simulate_dynamic_market(
            n=n,
            p=p,
            strategy="bayesian",
            fundamental_value=fundamental_value,
            signals=signals,
            informed_proportion=0,
            price_impact=price_impact,
            threshold=threshold
        )

        # identifying the experimental scenario
        data["scenario"] = f"price_impact_{price_impact}"

        # storing investor-level observations
        all_results.append(data)

        # calculating market-level summary statistics
        summary = calculate_dynamic_metrics(data)

        summary["scenario"] = f"price_impact_{price_impact}"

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

    # running the price feedback experiment
    results, summaries = test_price_feedback()

    # creating the results directory if it does not exist
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    # saving investor-level observations
    results.to_csv(
        results_dir / "price_feedback.csv",
        index=False
    )

    # saving market-level summary statistics
    summaries.to_csv(
        results_dir / "price_feedback_summary.csv",
        index=False
    )

    # displaying cascade-related summary statistics
    cascade_columns = [
        "price_impact",
        "first_cascade",
        "first_cascade_break",
        "initial_cascade_duration",
        "cascade_terminated",
        "num_cascades",
        "longest_cascade",
        "cascade_rate",
        "incorrect_cascade_rate",
        "first_hold",
        "informative_holds",
        "noninformative_holds",
        "information_revelation_rate"
    ]

    print("\nPrice Feedback and Information Cascades:\n")

    print(
        summaries[cascade_columns]
        .round(4)
        .to_string(index=False)
    )

    # displaying financial summary statistics
    financial_columns = [
        "price_impact",
        "final_price",
        "num_buys",
        "num_sells",
        "num_holds",
        "hold_rate",
        "decision_accuracy",
        "trade_accuracy",
        "cumulative_return",
        "volatility",
        "mean_absolute_log_return",
        "mean_absolute_mispricing",
        "final_mispricing",
        "total_profit_loss",
        "belief_in_true_state"
    ]

    print("\nFinancial Performance Summary:\n")

    print(
        summaries[financial_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nPrice feedback experiment results saved successfully.")