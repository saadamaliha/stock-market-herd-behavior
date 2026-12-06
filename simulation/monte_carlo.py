import numpy as np
import pandas as pd
from pathlib import Path

from simulation.market import HIGH_VALUE, LOW_VALUE
from simulation.dynamic_simulator import simulate_dynamic_market
from simulation.metrics import calculate_dynamic_metrics


def generate_market_inputs(
    n,
    p,
    informed_accuracy,
    informed_proportion,
    seed
):
    """
    Generates fundamental value, individual signal
    accuracies, and private signals using common random
    draws across experimental configurations.
    """

    rng = np.random.default_rng(seed)

    # randomly selecting the true fundamental value
    fundamental_value = int(
        rng.choice([HIGH_VALUE, LOW_VALUE])
    )

    # generating a random ordering of investors
    investor_order = rng.permutation(n)

    # generating random draws for private information
    signal_draws = rng.random(n)

    # determining the number of informed investors
    num_informed = round(n * informed_proportion)

    # initially assigning regular signal accuracy
    # to all investors
    accuracies = np.full(n, p, dtype=float)

    # assigning higher signal accuracy to
    # selected investors
    informed_indices = investor_order[:num_informed]

    accuracies[informed_indices] = informed_accuracy

    # determining the correct private signal
    if fundamental_value == HIGH_VALUE:
        correct_signal = 1
    else:
        correct_signal = -1

    # generating private signals based on each
    # investor's individual signal accuracy
    signals = []

    for i in range(n):

        if signal_draws[i] < accuracies[i]:
            signal = correct_signal
        else:
            signal = -correct_signal

        signals.append(signal)

    return fundamental_value, accuracies, signals


def run_monte_carlo(
    experiment,
    configuration,
    num_simulations=1000,
    n=100,
    p=0.7,
    strategy="bayesian",
    alpha=0.5,
    informed_accuracy=0.9,
    informed_proportion=0,
    price_impact=0.005,
    threshold=0.02,
    base_seed=42
):
    """
    Runs repeated market simulations under
    a particular experimental configuration.
    """

    # storing market-level summary statistics
    all_summaries = []

    for i in range(num_simulations):

        # using the same sequence of seeds across
        # different experimental configurations
        seed = base_seed + i

        # generating reproducible market conditions
        fundamental_value, accuracies, signals = (
            generate_market_inputs(
                n=n,
                p=p,
                informed_accuracy=informed_accuracy,
                informed_proportion=informed_proportion,
                seed=seed
            )
        )

        # simulating sequential investor decisions
        data = simulate_dynamic_market(
            n=n,
            p=p,
            strategy=strategy,
            alpha=alpha,
            fundamental_value=fundamental_value,
            signals=signals,
            informed_accuracy=informed_accuracy,
            informed_proportion=informed_proportion,
            accuracies=accuracies,
            price_impact=price_impact,
            threshold=threshold
        )

        # calculating market-level summary statistics
        summary = calculate_dynamic_metrics(data)

        # identifying the experiment and simulation
        summary["experiment"] = experiment
        summary["configuration"] = configuration
        summary["simulation_id"] = i + 1
        summary["seed"] = seed

        all_summaries.append(summary)

    # converting simulation-level observations
    # into a dataframe
    return pd.DataFrame(all_summaries)


def summarize_results(results):
    """
    Calculates aggregate statistics and approximate
    95% confidence intervals across simulated markets.
    """

    # selecting metrics relevant to our research questions
    metrics = [
        "private_signal_accuracy",
        "decision_accuracy",
        "trade_accuracy",
        "regular_decision_accuracy",
        "informed_decision_accuracy",
        "hold_rate",
        "cascade_occurred",
        "cascade_rate",
        "incorrect_cascade_rate",
        "incorrect_cascade_ratio",
        "first_cascade",
        "initial_cascade_duration",
        "longest_cascade",
        "num_cascades",
        "cascade_terminated",
        "information_revelation_rate",
        "informative_holds",
        "signal_independence_rate",
        "final_price",
        "cumulative_return",
        "volatility",
        "mean_absolute_log_return",
        "mean_absolute_mispricing",
        "final_mispricing",
        "max_absolute_mispricing",
        "mispricing_reduction",
        "total_profit_loss",
        "average_profit_loss",
        "belief_in_true_state"
    ]

    summaries = []

    # grouping simulations by experimental configuration
    grouped = results.groupby(
        ["experiment", "configuration"],
        sort=False
    )

    for (experiment, configuration), group in grouped:

        for metric in metrics:

            # measuring cascade duration and termination
            # only in markets where a cascade occurred
            if metric in [
                "initial_cascade_duration",
                "longest_cascade",
                "cascade_terminated"
            ]:

                values = group.loc[
                    group["cascade_occurred"],
                    metric
                ]

            else:

                values = group[metric]

            # removing undefined observations
            # and converting boolean values to numbers
            values = values.dropna().astype(float)

            count = len(values)

            # calculating summary statistics
            if count == 0:

                mean = np.nan
                std = np.nan
                standard_error = np.nan
                ci_lower = np.nan
                ci_upper = np.nan

            else:

                mean = values.mean()
                std = values.std(ddof=1)

                # calculating the standard error
                standard_error = std / np.sqrt(count)

                # calculating an approximate
                # 95% confidence interval
                ci_lower = mean - 1.96 * standard_error
                ci_upper = mean + 1.96 * standard_error

            summaries.append({
                "experiment": experiment,
                "configuration": configuration,
                "metric": metric,
                "num_simulations": len(group),
                "valid_observations": count,
                "mean": mean,
                "std": std,
                "standard_error": standard_error,
                "ci_lower": ci_lower,
                "ci_upper": ci_upper
            })

    return pd.DataFrame(summaries)


def run_experiments(num_simulations=1000):
    """
    Conducts four Monte Carlo experiments to examine
    investor strategies, social influence, asymmetric
    information, and market liquidity.
    """

    all_results = []

    # --------------------------------------------------
    # experiment A: comparing investor strategies
    # --------------------------------------------------

    strategies = [
        "independent",
        "bayesian",
        "herd"
    ]

    for strategy in strategies:

        print(
            "Running strategy comparison:",
            strategy,
            flush=True
        )

        results = run_monte_carlo(
            experiment="strategy_comparison",
            configuration=strategy,
            strategy=strategy,
            num_simulations=num_simulations
        )

        all_results.append(results)

    # --------------------------------------------------
    # experiment B: varying social influence
    # --------------------------------------------------

    alpha_values = [
        0,
        0.25,
        0.5,
        0.75,
        1
    ]

    for alpha in alpha_values:

        print(
            "Running social influence experiment:",
            alpha,
            flush=True
        )

        results = run_monte_carlo(
            experiment="social_influence",
            configuration=f"alpha_{alpha}",
            strategy="herd",
            alpha=alpha,
            num_simulations=num_simulations
        )

        all_results.append(results)

    # --------------------------------------------------
    # experiment C: varying information asymmetry
    # --------------------------------------------------

    informed_proportions = [
        0,
        0.1,
        0.25,
        0.5,
        0.75,
        1
    ]

    for proportion in informed_proportions:

        print(
            "Running asymmetric information experiment:",
            proportion,
            flush=True
        )

        results = run_monte_carlo(
            experiment="asymmetric_information",
            configuration=f"informed_{proportion}",
            strategy="bayesian",
            informed_proportion=proportion,
            num_simulations=num_simulations
        )

        all_results.append(results)

    # --------------------------------------------------
    # experiment D: varying market liquidity
    # --------------------------------------------------

    price_impacts = [
        0,
        0.001,
        0.005,
        0.01,
        0.02
    ]

    for price_impact in price_impacts:

        print(
            "Running market liquidity experiment:",
            price_impact,
            flush=True
        )

        results = run_monte_carlo(
            experiment="market_liquidity",
            configuration=f"price_impact_{price_impact}",
            strategy="bayesian",
            price_impact=price_impact,
            num_simulations=num_simulations
        )

        all_results.append(results)

    # combining simulation-level observations
    results = pd.concat(
        all_results,
        ignore_index=True
    )

    # calculating aggregate summary statistics
    summaries = summarize_results(results)

    return results, summaries


if __name__ == "__main__":

    # initially running a small number of simulations
    # to test whether all experiments work correctly
    NUM_SIMULATIONS = 1000

    results, summaries = run_experiments(
        num_simulations=NUM_SIMULATIONS
    )

    # creating a separate directory for
    # monte carlo experiment results
    results_dir = Path("results/monte_carlo")
    results_dir.mkdir(parents=True, exist_ok=True)

    # saving simulation-level observations
    results.to_csv(
        results_dir / "monte_carlo_results.csv",
        index=False
    )

    # saving aggregate summary statistics
    summaries.to_csv(
        results_dir / "monte_carlo_summary.csv",
        index=False
    )

    # saving results from each experiment separately
    for experiment, group in results.groupby("experiment"):

        group.to_csv(
            results_dir / f"{experiment}_results.csv",
            index=False
        )

    # saving aggregate statistics for each experiment
    for experiment, group in summaries.groupby("experiment"):

        group.to_csv(
            results_dir / f"{experiment}_summary.csv",
            index=False
        )

    # selecting important metrics for initial comparison
    selected_metrics = [
        "decision_accuracy",
        "trade_accuracy",
        "cascade_rate",
        "incorrect_cascade_rate",
        "information_revelation_rate",
        "mean_absolute_mispricing",
        "final_mispricing",
        "total_profit_loss",
        "belief_in_true_state"
    ]

    # creating a more readable summary table
    comparison = summaries[
        summaries["metric"].isin(selected_metrics)
    ].pivot(
        index=["experiment", "configuration"],
        columns="metric",
        values="mean"
    ).reset_index()

    comparison = comparison[
        ["experiment", "configuration"] + selected_metrics
    ]

    # saving the comparison table
    comparison.to_csv(
        results_dir / "monte_carlo_comparison.csv",
        index=False
    )

    print("\nMonte Carlo Summary:\n")

    print(
        comparison.round(4).to_string(index=False)
    )

    print("\nNumber of simulated markets:", len(results))

    print(
        "Total investor decisions:",
        results["num_investors"].sum()
    )

    print("\nMonte Carlo results saved successfully.")