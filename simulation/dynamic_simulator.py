import numpy as np
import pandas as pd
from pathlib import Path

from simulation.market import (
    generate_fundamental_value,
    generate_signals,
    generate_accuracies,
    update_price,
    HIGH_VALUE,
    LOW_VALUE,
    INITIAL_PRICE
)

from simulation.beliefs import update_public_belief

from simulation.investors import (
    get_belief,
    estimate_value,
    calculate_expected_return,
    get_dynamic_decision,
    dynamic_hypothetical_decisions,
    detect_dynamic_cascade
)


def simulate_dynamic_market(
    n=100,
    p=0.7,
    strategy="bayesian",
    alpha=0.5,
    seed=None,
    fundamental_value=None,
    signals=None,
    informed_accuracy=0.9,
    informed_proportion=0,
    accuracies=None,
    initial_price=INITIAL_PRICE,
    price_impact=0.005,
    threshold=0.02
):
    """
    Simulates sequential investor decisions
    in a stock market with dynamic pricing
    and asymmetric information.
    """

    rng = np.random.default_rng(seed)

    # generating the true fundamental value if
    # one has not been specified
    if fundamental_value is None:
        fundamental_value = generate_fundamental_value(rng)

    # assigning individual signal accuracies
    if accuracies is None:

        if informed_proportion == 0:
            accuracies = [p] * n

        else:
            accuracies = generate_accuracies(
                n=n,
                regular_accuracy=p,
                informed_accuracy=informed_accuracy,
                informed_proportion=informed_proportion,
                rng=rng
            )

    # making sure each investor has a signal accuracy
    if len(accuracies) != n:
        raise ValueError("Expected one accuracy per investor.")

    # generating private signals based on
    # each investor's individual signal accuracy
    if signals is None:
        signals = generate_signals(
            fundamental_value,
            n,
            accuracies,
            rng
        )

    # making sure each investor has a private signal
    if len(signals) != n:
        raise ValueError("Expected one signal per investor.")

    # initially, both fundamental values are equally likely
    q = 0.5

    # setting the initial market price
    price = initial_price

    # keeping track of previous trading decisions
    num_buys = 0
    num_sells = 0
    num_holds = 0

    # storing investor-level observations
    results = []

    # investors make their decisions sequentially
    for i in range(n):

        signal = signals[i]

        # retrieving individual signal accuracy
        p_i = accuracies[i]

        # identifying better-informed investors
        informed = p_i > p

        # checking whether any previous directional
        # trading decisions are available
        # excluding hold decisions
        if num_buys + num_sells == 0:
            sentiment = None
        else:
            sentiment = num_buys / (num_buys + num_sells)

        # calculating the investor's belief
        belief = get_belief(
            strategy, q, p_i, signal, sentiment, alpha
        )

        # estimating the fundamental value
        estimated_value = estimate_value(belief)

        # calculating expected return at the current price
        expected_return = calculate_expected_return(
            belief, price
        )

        # determining whether the investor
        # buys, sells, or holds the stock
        action = get_dynamic_decision(
            belief, price, threshold
        )

        # calculating hypothetical decisions
        # under both possible private signals
        bullish_action, bearish_action = (
            dynamic_hypothetical_decisions(
                strategy,
                q,
                p_i,
                sentiment,
                alpha,
                price,
                threshold
            )
        )

        # checking whether the investor's decision
        # reveals their private information
        informative = bullish_action != bearish_action

        # checking whether the investor's decision
        # is independent of their private information
        signal_independent = not informative

        # identifying non-informative hold decisions
        noninformative_hold = (
            signal_independent and action == 0
        )

        # checking whether the investor is participating
        # in a social information cascade
        cascade = detect_dynamic_cascade(
            bullish_action,
            bearish_action,
            p_i,
            price,
            threshold
        )

        # calculating the actual return from buying
        # using the true fundamental value
        true_return = (fundamental_value - price) / price

        # determining the correct action using
        # the same trading threshold
        if true_return > threshold:
            correct_action = 1

        elif true_return < -threshold:
            correct_action = -1

        else:
            correct_action = 0

        # checking whether the investor made the same
        # decision as an investor who knows the true value
        correct_decision = action == correct_action

        # checking whether the cascade trade
        # moves against the true fundamental value
        incorrect_cascade = (
            cascade and action * true_return < 0
        )

        # calculating profit or loss assuming
        # the position is entered at the current price
        # and settles at the true fundamental value
        profit_loss = action * (fundamental_value - price)

        # updating public belief based on
        # information revealed through the action
        q_after = update_public_belief(
            q,
            p_i,
            action,
            bullish_action,
            bearish_action
        )

        # updating the market price based on
        # the investor's trading decision
        price_after = update_price(
            price,
            action,
            price_impact
        )

        # calculating the market return following
        # the investor's trading decision
        market_return = (price_after - price) / price

        # calculating log return
        log_return = np.log(price_after / price)

        # calculating mispricing before the decision
        mispricing_before = (
            price - fundamental_value
        ) / fundamental_value

        # calculating mispricing after the decision
        mispricing_after = (
            price_after - fundamental_value
        ) / fundamental_value

        # storing investor-level observations
        results.append({
            "investor_id": i + 1,
            "strategy": strategy,
            "fundamental_value": fundamental_value,
            "initial_price": initial_price,
            "market_price": price,
            "market_price_after": price_after,
            "signal_accuracy": p_i,
            "regular_accuracy": p,
            "informed_accuracy": informed_accuracy,
            "informed": informed,
            "alpha": alpha,
            "price_impact": price_impact,
            "threshold": threshold,
            "private_signal": signal,
            "public_belief": q,
            "investor_belief": belief,
            "market_sentiment": sentiment,
            "estimated_value": estimated_value,
            "expected_return": expected_return,
            "true_return": true_return,
            "action": action,
            "action_if_bullish": bullish_action,
            "action_if_bearish": bearish_action,
            "informative": informative,
            "signal_independent": signal_independent,
            "noninformative_hold": noninformative_hold,
            "cascade": cascade,
            "correct_action": correct_action,
            "correct_decision": correct_decision,
            "incorrect_cascade": incorrect_cascade,
            "profit_loss": profit_loss,
            "market_return": market_return,
            "log_return": log_return,
            "mispricing_before": mispricing_before,
            "mispricing_after": mispricing_after,
            "public_belief_after": q_after
        })

        # updating the number of previous trading decisions
        if action == 1:
            num_buys += 1

        elif action == -1:
            num_sells += 1

        else:
            num_holds += 1

        # updating public belief for the next investor
        q = q_after

        # updating the market price for the next investor
        price = price_after

    # converting observations into a dataframe
    return pd.DataFrame(results)


if __name__ == "__main__":

    # testing dynamic pricing under homogeneous
    # and asymmetric information
    scenarios = {
        "homogeneous": [0.7, 0.7, 0.7, 0.7, 0.7],
        "asymmetric": [0.7, 0.7, 0.7, 0.9, 0.7]
    }

    all_results = []
    all_summaries = []

    for scenario, accuracies in scenarios.items():

        data = simulate_dynamic_market(
            n=5,
            p=0.7,
            strategy="bayesian",
            fundamental_value=80,
            signals=[1, 1, -1, -1, -1],
            accuracies=accuracies,
            price_impact=0.005,
            threshold=0.02
        )

        # identifying the experimental scenario
        data["scenario"] = scenario

        all_results.append(data)

        # selecting relevant investor-level observations
        columns = [
            "investor_id",
            "signal_accuracy",
            "private_signal",
            "public_belief",
            "investor_belief",
            "estimated_value",
            "market_price",
            "expected_return",
            "action",
            "market_price_after",
            "cascade",
            "informative",
            "profit_loss"
        ]

        print("\nScenario:", scenario)

        print(
            data[columns].round(4).to_string(index=False)
        )

        # calculating preliminary market-level statistics
        summary = {
            "scenario": scenario,
            "strategy": data["strategy"].iloc[0],
            "fundamental_value": data["fundamental_value"].iloc[0],
            "initial_price": data["initial_price"].iloc[0],
            "final_price": data["market_price_after"].iloc[-1],
            "num_investors": len(data),
            "num_informed": data["informed"].sum(),
            "num_buys": (data["action"] == 1).sum(),
            "num_sells": (data["action"] == -1).sum(),
            "num_holds": (data["action"] == 0).sum(),
            "decision_accuracy": data["correct_decision"].mean(),
            "cascade_rate": data["cascade"].mean(),
            "incorrect_cascade_rate": data["incorrect_cascade"].mean(),
            "information_revelation_rate": data["informative"].mean(),
            "total_profit_loss": data["profit_loss"].sum(),
            "average_profit_loss": data["profit_loss"].mean(),
            "initial_mispricing": data["mispricing_before"].iloc[0],
            "final_mispricing": data["mispricing_after"].iloc[-1],
            "mean_absolute_mispricing": (
                data["mispricing_after"].abs().mean()
            ),
            "final_public_belief": data["public_belief_after"].iloc[-1]
        }

        all_summaries.append(summary)

    # combining observations from both scenarios
    results = pd.concat(
        all_results,
        ignore_index=True
    )

    summaries = pd.DataFrame(all_summaries)

    # creating the results directory if it does not exist
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    # saving investor-level observations
    results.to_csv(
        results_dir / "dynamic_simulation.csv",
        index=False
    )

    # saving market-level summary statistics
    summaries.to_csv(
        results_dir / "dynamic_simulation_summary.csv",
        index=False
    )

    print("\nDynamic Simulation Summary:\n")

    print(summaries.round(4).to_string(index=False))

    print("\nDynamic simulation results saved successfully.")