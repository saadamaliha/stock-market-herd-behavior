import numpy as np
import pandas as pd
from pathlib import Path

from simulation.market import (
    generate_fundamental_value,
    generate_signals,
    generate_accuracies,
    HIGH_VALUE,
    LOW_VALUE,
    INITIAL_PRICE
)

from simulation.beliefs import update_public_belief

from simulation.investors import (
    get_belief,
    estimate_value,
    get_decision,
    hypothetical_decisions,
    detect_cascade
)


def simulate_market(
    n=100,
    p=0.7,
    strategy="bayesian",
    alpha=0.5,
    seed=None,
    fundamental_value=None,
    signals=None,
    informed_accuracy=0.9,
    informed_proportion=0,
    accuracies=None
):
    """
    Simulates sequential investor decisions
    in a fixed-price stock market with homogeneous
    or asymmetric information.
    """

    rng = np.random.default_rng(seed)

    # generating the true fundamental value if
    # one has not been specified
    if fundamental_value is None:
        fundamental_value = generate_fundamental_value(rng)

    # assigning individual signal accuracies if
    # they have not been specified
    if accuracies is None:

        # keeping the original signal generation process
        # if there are no better-informed investors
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

    # keeping track of previous trading decisions
    num_buys = 0
    num_sells = 0

    # storing observations for each investor
    results = []

    # investors make their decisions sequentially
    for i in range(n):

        signal = signals[i]

        # retrieving the investor's individual signal accuracy
        p_i = accuracies[i]

        # identifying whether the investor has
        # better information than regular investors
        informed = p_i > p

        # calculating market sentiment based on
        # previous investors' trading decisions
        if num_buys + num_sells == 0:
            sentiment = 0.5
        else:
            sentiment = num_buys / (num_buys + num_sells)

        # calculating the investor's belief based on
        # their strategy and individual signal accuracy
        belief = get_belief(
            strategy, q, p_i, signal, sentiment, alpha
        )

        # estimating what the investor believes
        # the stock is actually worth
        estimated_value = estimate_value(belief)

        # determining the investor's trading decision
        action = get_decision(belief, signal)

        # calculating what the investor would have done
        # under both possible private signals
        bullish_action, bearish_action = hypothetical_decisions(
            strategy, q, p_i, sentiment, alpha
        )

        # checking whether the investor's decision
        # is independent of their private information
        cascade = detect_cascade(
            bullish_action, bearish_action
        )

        # determining the correct trading decision
        # based on the true fundamental value
        if fundamental_value == HIGH_VALUE:
            correct_action = 1
        else:
            correct_action = -1

        # checking whether the investor made
        # the correct trading decision
        correct_decision = action == correct_action

        # checking whether the investor is participating
        # in an information cascade in the wrong direction
        incorrect_cascade = cascade and not correct_decision

        # calculating profit or loss assuming a one-unit
        # long or short position that settles at
        # the true fundamental value
        profit_loss = action * (fundamental_value - INITIAL_PRICE)

        # updating public belief based on the information
        # revealed through the investor's trading decision
        # and the reliability of their private information
        q_after = update_public_belief(
            q, p_i, action, bullish_action, bearish_action
        )

        # storing investor-level observations
        # for further analysis
        results.append({
            "investor_id": i + 1,
            "strategy": strategy,
            "fundamental_value": fundamental_value,
            "market_price": INITIAL_PRICE,
            "signal_accuracy": p_i,
            "regular_accuracy": p,
            "informed_accuracy": informed_accuracy,
            "informed": informed,
            "alpha": alpha,
            "private_signal": signal,
            "public_belief": q,
            "investor_belief": belief,
            "market_sentiment": sentiment,
            "estimated_value": estimated_value,
            "action": action,
            "action_if_bullish": bullish_action,
            "action_if_bearish": bearish_action,
            "cascade": cascade,
            "correct_decision": correct_decision,
            "incorrect_cascade": incorrect_cascade,
            "profit_loss": profit_loss,
            "public_belief_after": q_after
        })

        # updating the number of buy and sell decisions
        # so that the next investor can use this information
        if action == 1:
            num_buys += 1
        else:
            num_sells += 1

        # updating public belief for the next investor
        q = q_after

    # converting investor-level observations into a dataframe
    return pd.DataFrame(results)


if __name__ == "__main__":

    # testing whether incorrect information received
    # by early investors influences subsequent investors
    data = simulate_market(
        n=5,
        p=0.7,
        strategy="bayesian",
        fundamental_value=80,
        signals=[1, 1, -1, -1, -1]
    )

    # selecting relevant columns for our initial test
    columns = [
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

    print("\nTesting Classical Information Cascade Model:\n")

    print(data[columns].round(4).to_string(index=False))

    # calculating preliminary summary statistics
    print("\nSummary Statistics:")

    print("Fundamental value:", data["fundamental_value"].iloc[0])

    print("Market price:", INITIAL_PRICE)

    print("Number of investors:", len(data))

    print("Number of informed investors:", data["informed"].sum())

    print("Average signal accuracy:", data["signal_accuracy"].mean())

    print("Number of buy decisions:", (data["action"] == 1).sum())

    print("Number of sell decisions:", (data["action"] == -1).sum())

    print("Decision accuracy:", data["correct_decision"].mean())

    print("Cascade participation rate:", data["cascade"].mean())

    print("Incorrect cascade participation rate:",
          data["incorrect_cascade"].mean())

    print("Total profit/loss:", data["profit_loss"].sum())

    print("Final public belief:",
          round(data["public_belief_after"].iloc[-1], 4))

    # creating the results directory if it does not exist
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    # saving investor-level observations
    data.to_csv(
        results_dir / "classical_simulation.csv",
        index=False
    )

    # calculating market-level summary statistics
    summary = pd.DataFrame([{
        "strategy": data["strategy"].iloc[0],
        "fundamental_value": data["fundamental_value"].iloc[0],
        "market_price": INITIAL_PRICE,
        "num_investors": len(data),
        "signal_accuracy": data["signal_accuracy"].mean(),
        "regular_accuracy": data["regular_accuracy"].iloc[0],
        "informed_accuracy": data["informed_accuracy"].iloc[0],
        "num_informed": data["informed"].sum(),
        "informed_proportion": data["informed"].mean(),
        "num_buys": (data["action"] == 1).sum(),
        "num_sells": (data["action"] == -1).sum(),
        "decision_accuracy": data["correct_decision"].mean(),
        "cascade_rate": data["cascade"].mean(),
        "incorrect_cascade_rate": data["incorrect_cascade"].mean(),
        "total_profit_loss": data["profit_loss"].sum(),
        "average_profit_loss": data["profit_loss"].mean(),
        "final_public_belief": data["public_belief_after"].iloc[-1]
    }])

    # saving market-level summary statistics
    summary.to_csv(
        results_dir / "classical_summary.csv",
        index=False
    )

    print("\nClassical simulation results saved successfully.")

    # testing whether a better-informed investor
    # can disrupt an existing information cascade
    asymmetric_data = simulate_market(
        n=5,
        p=0.7,
        strategy="bayesian",
        fundamental_value=80,
        signals=[1, 1, -1, -1, -1],
        accuracies=[0.7, 0.7, 0.7, 0.9, 0.7]
    )

    print("\nTesting Asymmetric Information:\n")

    print(
        asymmetric_data[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nAsymmetric Information Summary:")

    print("Number of informed investors:",
          asymmetric_data["informed"].sum())

    print("Decision accuracy:",
          asymmetric_data["correct_decision"].mean())

    print("Cascade participation rate:",
          asymmetric_data["cascade"].mean())

    print("Total profit/loss:",
          asymmetric_data["profit_loss"].sum())

    print("Final public belief:",
          round(asymmetric_data["public_belief_after"].iloc[-1], 4))