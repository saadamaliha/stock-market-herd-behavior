import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path


def load_results():
    """
    Loads market-level observations from the
    Monte Carlo experiments.
    """

    file_path = Path(
        "results/monte_carlo/monte_carlo_results.csv"
    )

    return pd.read_csv(file_path)


def paired_comparison(
    data,
    experiment,
    configuration_a,
    configuration_b,
    metric
):
    """
    Calculates paired differences, t-statistics,
    p-values, and 95% confidence intervals between
    two experimental configurations.
    """

    # selecting observations from the first configuration
    group_a = data[
        (data["experiment"] == experiment) &
        (data["configuration"] == configuration_a)
    ]

    # selecting observations from the second configuration
    group_b = data[
        (data["experiment"] == experiment) &
        (data["configuration"] == configuration_b)
    ]

    # matching markets using simulation ids and seeds
    paired_data = group_a[
        ["simulation_id", "seed", metric]
    ].merge(
        group_b[["simulation_id", "seed", metric]],
        on=["simulation_id", "seed"],
        suffixes=("_a", "_b"),
        validate="one_to_one"
    )

    # removing observations where the metric is undefined
    paired_data = paired_data.dropna()

    # retrieving matched observations
    values_a = paired_data[f"{metric}_a"]
    values_b = paired_data[f"{metric}_b"]

    # calculating differences between matched markets
    differences = values_a.astype(float) - values_b.astype(float)

    # calculating the number of valid matched observations
    n = len(differences)

    if n < 2:
        raise ValueError(
            "At least two valid matched observations are required."
        )

    # calculating average outcomes
    mean_a = values_a.mean()
    mean_b = values_b.mean()

    # calculating the mean and standard deviation
    # of the paired differences
    mean_difference = differences.mean()
    std_difference = differences.std(ddof=1)

    # calculating the standard error
    standard_error = std_difference / np.sqrt(n)

    # calculating the critical value from
    # the t-distribution
    critical_value = stats.t.ppf(
        0.975,
        df=n - 1
    )

    # calculating the 95% confidence interval
    ci_lower = (
        mean_difference -
        critical_value * standard_error
    )

    ci_upper = (
        mean_difference +
        critical_value * standard_error
    )

    # conducting a paired t-test
    if standard_error == 0:

        if mean_difference == 0:
            t_statistic = np.nan
            p_value = np.nan
        else:
            t_statistic = np.sign(mean_difference) * np.inf
            p_value = 0.0

    else:

        t_statistic, p_value = stats.ttest_rel(
            values_a.astype(float),
            values_b.astype(float)
        )

    # calculating the relative percentage change
    # using configuration b as the reference group
    if mean_b != 0:
        relative_change = (
            (mean_a - mean_b) / mean_b
        ) * 100
    else:
        relative_change = np.nan

    return {
        "experiment": experiment,
        "configuration_a": configuration_a,
        "configuration_b": configuration_b,
        "metric": metric,
        "num_pairs": n,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "mean_difference": mean_difference,
        "std_difference": std_difference,
        "standard_error": standard_error,
        "t_statistic": t_statistic,
        "degrees_of_freedom": n - 1,
        "p_value": p_value,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "relative_change_pct": relative_change,
        "significant_5pct": (
            p_value < 0.05 if not np.isnan(p_value) else None
        ),
        "significant_1pct": (
            p_value < 0.01 if not np.isnan(p_value) else None
        )
    }


def test_hypotheses(data):
    """
    Conducts paired statistical comparisons for
    the four main research hypotheses.
    """

    all_comparisons = []

    # --------------------------------------------------
    # hypothesis 1: comparing investor strategies
    # --------------------------------------------------

    strategy_metrics = [
        "decision_accuracy",
        "trade_accuracy",
        "cascade_rate",
        "incorrect_cascade_rate",
        "information_revelation_rate",
        "mean_absolute_mispricing",
        "final_mispricing",
        "total_profit_loss"
    ]

    for configuration in ["independent", "herd"]:

        for metric in strategy_metrics:

            comparison = paired_comparison(
                data=data,
                experiment="strategy_comparison",
                configuration_a="bayesian",
                configuration_b=configuration,
                metric=metric
            )

            comparison["hypothesis"] = "H1"

            all_comparisons.append(comparison)

    # --------------------------------------------------
    # hypothesis 2: effects of social influence
    # --------------------------------------------------

    social_metrics = [
        "decision_accuracy",
        "cascade_rate",
        "incorrect_cascade_rate",
        "information_revelation_rate",
        "hold_rate",
        "mean_absolute_mispricing",
        "final_mispricing",
        "total_profit_loss"
    ]

    for configuration in [
        "alpha_0.25",
        "alpha_0.5",
        "alpha_0.75",
        "alpha_1"
    ]:

        for metric in social_metrics:

            comparison = paired_comparison(
                data=data,
                experiment="social_influence",
                configuration_a=configuration,
                configuration_b="alpha_0",
                metric=metric
            )

            comparison["hypothesis"] = "H2"

            all_comparisons.append(comparison)

    # --------------------------------------------------
    # hypothesis 3: effects of better-informed investors
    # --------------------------------------------------

    asymmetric_metrics = [
        "decision_accuracy",
        "regular_decision_accuracy",
        "trade_accuracy",
        "cascade_rate",
        "incorrect_cascade_rate",
        "information_revelation_rate",
        "mean_absolute_mispricing",
        "final_mispricing",
        "total_profit_loss"
    ]

    for configuration in [
        "informed_0.1",
        "informed_0.25",
        "informed_0.5",
        "informed_0.75",
        "informed_1"
    ]:

        for metric in asymmetric_metrics:

            # excluding regular investor accuracy
            # when all investors are informed
            if (
                configuration == "informed_1" and
                metric == "regular_decision_accuracy"
            ):
                continue

            comparison = paired_comparison(
                data=data,
                experiment="asymmetric_information",
                configuration_a=configuration,
                configuration_b="informed_0",
                metric=metric
            )

            comparison["hypothesis"] = "H3"

            all_comparisons.append(comparison)

    # --------------------------------------------------
    # hypothesis 4: effects of price feedback
    # --------------------------------------------------

    liquidity_metrics = [
        "decision_accuracy",
        "trade_accuracy",
        "cascade_rate",
        "incorrect_cascade_rate",
        "information_revelation_rate",
        "hold_rate",
        "volatility",
        "mean_absolute_log_return",
        "mean_absolute_mispricing",
        "final_mispricing",
        "total_profit_loss"
    ]

    for configuration in [
        "price_impact_0.001",
        "price_impact_0.005",
        "price_impact_0.01",
        "price_impact_0.02"
    ]:

        for metric in liquidity_metrics:

            comparison = paired_comparison(
                data=data,
                experiment="market_liquidity",
                configuration_a=configuration,
                configuration_b="price_impact_0",
                metric=metric
            )

            comparison["hypothesis"] = "H4"

            all_comparisons.append(comparison)

    # comparing adjacent price impact configurations
    # to investigate nonlinear effects on pricing efficiency
    adjacent_comparisons = [
        ("price_impact_0.01", "price_impact_0.005"),
        ("price_impact_0.02", "price_impact_0.01")
    ]

    for configuration_a, configuration_b in adjacent_comparisons:

        for metric in [
            "final_mispricing",
            "mean_absolute_mispricing",
            "volatility",
            "information_revelation_rate"
        ]:

            comparison = paired_comparison(
                data=data,
                experiment="market_liquidity",
                configuration_a=configuration_a,
                configuration_b=configuration_b,
                metric=metric
            )

            comparison["hypothesis"] = "H4"

            all_comparisons.append(comparison)

    return pd.DataFrame(all_comparisons)


def calculate_relative_changes(comparisons):
    """
    Converts selected proportion-based differences
    into percentage points for easier interpretation.
    """

    results = comparisons.copy()

    # identifying metrics measured as proportions
    proportion_metrics = [
        "decision_accuracy",
        "regular_decision_accuracy",
        "trade_accuracy",
        "cascade_rate",
        "incorrect_cascade_rate",
        "information_revelation_rate",
        "hold_rate",
        "mean_absolute_mispricing",
        "final_mispricing",
        "volatility",
        "mean_absolute_log_return"
    ]

    proportion_mask = results["metric"].isin(
        proportion_metrics
    )

    # converting differences into percentage points
    results["difference_pp"] = np.nan
    results["ci_lower_pp"] = np.nan
    results["ci_upper_pp"] = np.nan

    results.loc[
        proportion_mask,
        "difference_pp"
    ] = results.loc[
        proportion_mask,
        "mean_difference"
    ] * 100

    results.loc[
        proportion_mask,
        "ci_lower_pp"
    ] = results.loc[
        proportion_mask,
        "ci_lower"
    ] * 100

    results.loc[
        proportion_mask,
        "ci_upper_pp"
    ] = results.loc[
        proportion_mask,
        "ci_upper"
    ] * 100

    return results

def apply_holm_correction(comparisons):
    """
    Applies the Holm-Bonferroni correction
    to account for multiple hypothesis testing.
    """

    results = comparisons.copy()

    # excluding undefined p-values and sorting
    # valid p-values in ascending order
    valid_p_values = (
        results["p_value"]
        .dropna()
        .sort_values()
    )

    # determining the number of valid tests
    m = len(valid_p_values)

    # calculating adjusted p-values
    adjusted_p_values = (
        valid_p_values *
        np.arange(m, 0, -1)
    )

    # ensuring adjusted p-values are nondecreasing
    adjusted_p_values = (
        adjusted_p_values.cummax()
        .clip(upper=1)
    )

    # storing adjusted p-values using
    # the original observation indices
    results["holm_p_value"] = adjusted_p_values

    # determining statistical significance
    # after correcting for multiple testing
    results["holm_significant_5pct"] = (
        results["holm_p_value"] < 0.05
    ).astype("boolean")

    results["holm_significant_1pct"] = (
        results["holm_p_value"] < 0.01
    ).astype("boolean")

    # preserving undefined significance results
    undefined = results["holm_p_value"].isna()

    results.loc[
        undefined,
        "holm_significant_5pct"
    ] = pd.NA

    results.loc[
        undefined,
        "holm_significant_1pct"
    ] = pd.NA

    return results

if __name__ == "__main__":

    # loading monte carlo results
    data = load_results()

    # conducting paired statistical tests
    comparisons = test_hypotheses(data)

    # calculating percentage-point differences
    comparisons = calculate_relative_changes(comparisons)

    # correcting for multiple hypothesis testing
    comparisons = apply_holm_correction(comparisons)

    # creating the statistical analysis directory
    results_dir = Path("results/statistical_analysis")
    results_dir.mkdir(parents=True, exist_ok=True)

    # saving all statistical comparisons
    comparisons.to_csv(
        results_dir / "paired_comparisons.csv",
        index=False
    )

    # saving results separately for each hypothesis
    for hypothesis, group in comparisons.groupby("hypothesis"):

        group.to_csv(
            results_dir / f"{hypothesis}_comparisons.csv",
            index=False
        )

    # selecting important metrics for initial interpretation
    selected_metrics = [
        "decision_accuracy",
        "regular_decision_accuracy",
        "incorrect_cascade_rate",
        "information_revelation_rate",
        "final_mispricing"
    ]

    key_results = comparisons[
        comparisons["metric"].isin(selected_metrics)
    ]

    display_columns = [
        "hypothesis",
        "configuration_a",
        "configuration_b",
        "metric",
        "num_pairs",
        "difference_pp",
        "ci_lower_pp",
        "ci_upper_pp",
        "p_value",
        "significant_5pct",
        "holm_p_value",
        "holm_significant_5pct"
    ]

    # saving a simplified comparison table
    key_results[display_columns].to_csv(
        results_dir / "key_statistical_results.csv",
        index=False
    )

    # displaying the results
    print("\nPaired Statistical Comparisons:\n")

    print(
        key_results[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print(
        "\nTotal statistical comparisons:",
        len(comparisons)
    )

    print(
        "Significant comparisons at the 5% level:",
        (comparisons["significant_5pct"] == True).sum()
    )

    print(
        "Significant comparisons after Holm correction:",
        comparisons["holm_significant_5pct"].sum()
    )

    print("\nStatistical analysis results saved successfully.")