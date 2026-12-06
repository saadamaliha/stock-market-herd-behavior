import numpy as np
import pandas as pd
from pathlib import Path


def load_results():
    """
    Loads market-level observations from
    the Monte Carlo experiments.
    """

    file_path = Path(
        "results/monte_carlo/monte_carlo_results.csv"
    )

    return pd.read_csv(file_path)


def calculate_expected_shortfall(values, confidence=0.95):
    """
    Calculates the average of observations
    in the upper tail of a distribution.
    """

    # removing undefined observations
    values = values.dropna()

    if values.empty:
        return np.nan

    # determining the number of observations
    # in the worst tail of the distribution
    tail_size = max(
        1,
        int(np.ceil(round(len(values) * (1 - confidence), 10)))
    )

    # selecting the largest observations
    tail_values = values.nlargest(tail_size)

    return tail_values.mean()


def calculate_risk_metrics(data):
    """
    Calculates pricing risk and financial downside
    risk for a particular experimental configuration.
    """

    # retrieving absolute final mispricing
    mispricing = data["final_mispricing"].dropna()

    # retrieving aggregate investor profit and loss
    profit_loss = data["total_profit_loss"].dropna()

    # expressing negative profit as financial loss
    losses = -profit_loss

    # calculating the 95th percentile of mispricing
    mispricing_p95 = mispricing.quantile(0.95)

    # calculating average mispricing
    # among the worst 5% of markets
    mispricing_es95 = calculate_expected_shortfall(
        mispricing,
        confidence=0.95
    )

    # calculating probabilities of substantial
    # and severe pricing errors
    prob_mispricing_10 = (
        mispricing > 0.10
    ).mean()

    prob_mispricing_25 = (
        mispricing > 0.25
    ).mean()

    # calculating the probability of negative
    # aggregate investor profitability
    prob_loss = (profit_loss < 0).mean()

    # calculating the average loss conditional
    # on the market experiencing a loss
    negative_profit = profit_loss[profit_loss < 0]

    if negative_profit.empty:
        average_loss = np.nan
    else:
        average_loss = -negative_profit.mean()

    # calculating 95% value at risk
    var_95 = losses.quantile(0.95)

    # calculating 95% expected shortfall
    es_95 = calculate_expected_shortfall(
        losses,
        confidence=0.95
    )

    # calculating risk of incorrect cascades
    prob_incorrect_cascade = (
        data["incorrect_cascade_rate"] > 0
    ).mean()

    return {
        "num_simulations": len(data),

        # pricing risk
        "mean_final_mispricing": mispricing.mean(),
        "median_final_mispricing": mispricing.median(),
        "std_final_mispricing": mispricing.std(ddof=1),
        "mispricing_p95": mispricing_p95,
        "mispricing_es95": mispricing_es95,
        "max_final_mispricing": mispricing.max(),
        "prob_mispricing_above_10pct": prob_mispricing_10,
        "prob_mispricing_above_25pct": prob_mispricing_25,

        # financial downside risk
        "mean_profit_loss": profit_loss.mean(),
        "median_profit_loss": profit_loss.median(),
        "std_profit_loss": profit_loss.std(ddof=1),
        "min_profit_loss": profit_loss.min(),
        "max_profit_loss": profit_loss.max(),
        "prob_loss": prob_loss,
        "average_loss_given_loss": average_loss,
        "var_95": var_95,
        "es_95": es_95,

        # information cascade risk
        "prob_incorrect_cascade": prob_incorrect_cascade,
        "mean_incorrect_cascade_rate": (
            data["incorrect_cascade_rate"].mean()
        ),

        # additional market characteristics
        "mean_hold_rate": data["hold_rate"].mean(),
        "mean_volatility": data["volatility"].mean(),
        "mean_decision_accuracy": (
            data["decision_accuracy"].mean()
        ),
        "mean_trade_accuracy": (
            data["trade_accuracy"].mean()
        )
    }


def analyze_risk(data):
    """
    Calculates risk metrics across all
    experimental configurations.
    """

    all_results = []

    # grouping markets by experiment
    # and experimental configuration
    grouped = data.groupby(
        ["experiment", "configuration"],
        sort=False
    )

    for (experiment, configuration), group in grouped:

        # calculating risk metrics
        risk_metrics = calculate_risk_metrics(group)

        # identifying the experimental configuration
        risk_metrics["experiment"] = experiment
        risk_metrics["configuration"] = configuration

        all_results.append(risk_metrics)

    return pd.DataFrame(all_results)


def analyze_conditional_risk(data):
    """
    Examines risk separately for high-value
    and low-value fundamental states.
    """

    all_results = []

    # separating markets based on their
    # true fundamental value
    grouped = data.groupby(
        [
            "experiment",
            "configuration",
            "fundamental_value"
        ],
        sort=False
    )

    for (
        experiment,
        configuration,
        fundamental_value
    ), group in grouped:

        # calculating risk metrics within each state
        risk_metrics = calculate_risk_metrics(group)

        risk_metrics["experiment"] = experiment
        risk_metrics["configuration"] = configuration
        risk_metrics["fundamental_value"] = fundamental_value

        all_results.append(risk_metrics)

    return pd.DataFrame(all_results)


if __name__ == "__main__":

    # loading market-level monte carlo results
    data = load_results()

    # calculating risk across all configurations
    risk_results = analyze_risk(data)

    # calculating risk conditional on fundamental value
    conditional_results = analyze_conditional_risk(data)

    # creating the risk analysis results directory
    results_dir = Path("results/risk_analysis")
    results_dir.mkdir(parents=True, exist_ok=True)

    # saving complete risk analysis
    risk_results.to_csv(
        results_dir / "risk_summary.csv",
        index=False
    )

    # saving conditional risk analysis
    conditional_results.to_csv(
        results_dir / "conditional_risk_summary.csv",
        index=False
    )

    # saving results separately for each experiment
    for experiment, group in risk_results.groupby(
        "experiment"
    ):

        group.to_csv(
            results_dir / f"{experiment}_risk.csv",
            index=False
        )

    # selecting important pricing risk metrics
    pricing_columns = [
        "experiment",
        "configuration",
        "mean_final_mispricing",
        "median_final_mispricing",
        "mispricing_p95",
        "mispricing_es95",
        "prob_mispricing_above_10pct",
        "prob_mispricing_above_25pct"
    ]

    # selecting important financial risk metrics
    financial_columns = [
        "experiment",
        "configuration",
        "mean_profit_loss",
        "median_profit_loss",
        "prob_loss",
        "average_loss_given_loss",
        "var_95",
        "es_95",
        "min_profit_loss"
    ]

    # saving simplified pricing risk results
    risk_results[pricing_columns].to_csv(
        results_dir / "pricing_risk_comparison.csv",
        index=False
    )

    # saving simplified financial risk results
    risk_results[financial_columns].to_csv(
        results_dir / "financial_risk_comparison.csv",
        index=False
    )

    # displaying pricing risk results
    print("\nPricing Risk Analysis:\n")

    print(
        risk_results[pricing_columns]
        .round(4)
        .to_string(index=False)
    )

    # displaying financial risk results
    print("\nFinancial Downside Risk Analysis:\n")

    print(
        risk_results[financial_columns]
        .round(4)
        .to_string(index=False)
    )

    print(
        "\nExperimental configurations:",
        len(risk_results)
    )

    print(
        "Conditional risk configurations:",
        len(conditional_results)
    )

    print("\nRisk analysis results saved successfully.")