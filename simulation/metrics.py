import pandas as pd

from simulation.market import HIGH_VALUE


def calculate_metrics(data):
    """
    Calculates market-level summary statistics
    from investor-level simulation results.
    """

    fundamental_value = data["fundamental_value"].iloc[0]
    market_price = data["market_price"].iloc[0]

    # determining which private signal is correct
    if fundamental_value == HIGH_VALUE:
        correct_signal = 1
    else:
        correct_signal = -1

    # calculating the proportion of investors
    # who received correct private information
    private_signal_accuracy = (
        data["private_signal"] == correct_signal
    ).mean()

    # calculating the proportion of investors
    # who made the correct trading decision
    decision_accuracy = data["correct_decision"].mean()

    # identifying regular and better-informed investors
    informed_data = data[data["informed"]]
    regular_data = data[~data["informed"]]

    # calculating decision accuracy for better-informed investors
    informed_decision_accuracy = (
        informed_data["correct_decision"].mean()
    )

    # calculating decision accuracy for regular investors
    regular_decision_accuracy = (
        regular_data["correct_decision"].mean()
    )

    # calculating the proportion of informed investors
    informed_proportion = data["informed"].mean()

    # identifying investors participating in cascades
    cascade_data = data[data["cascade"]]

    # determining when the first cascade begins
    if cascade_data.empty:
        first_cascade = None
    else:
        first_cascade = cascade_data["investor_id"].iloc[0]

    # calculating the proportion of cascade participants
    # who made incorrect trading decisions
    if cascade_data.empty:
        incorrect_cascade_ratio = None
    else:
        incorrect_cascade_ratio = (
            cascade_data["incorrect_cascade"].mean()
        )

    # calculating the number of decisions that
    # reveal private information
    informative_decisions = (~data["cascade"]).sum()

    # calculating the final public belief
    final_belief = data["public_belief_after"].iloc[-1]

    # determining the probability associated
    # with the true fundamental state
    if fundamental_value == HIGH_VALUE:
        belief_in_true_state = final_belief
    else:
        belief_in_true_state = 1 - final_belief

    return {
        "strategy": data["strategy"].iloc[0],
        "alpha": data["alpha"].iloc[0],
        "fundamental_value": fundamental_value,
        "market_price": market_price,
        "num_investors": len(data),
        "signal_accuracy": data["signal_accuracy"].mean(),
        "regular_accuracy": data["regular_accuracy"].iloc[0],
        "informed_accuracy": data["informed_accuracy"].iloc[0],
        "num_regular": len(regular_data),
        "num_informed": len(informed_data),
        "informed_proportion": informed_proportion,
        "private_signal_accuracy": private_signal_accuracy,
        "num_buys": (data["action"] == 1).sum(),
        "num_sells": (data["action"] == -1).sum(),
        "decision_accuracy": decision_accuracy,
        "regular_decision_accuracy": regular_decision_accuracy,
        "informed_decision_accuracy": informed_decision_accuracy,
        "accuracy_improvement": (
            decision_accuracy - private_signal_accuracy
        ),
        "cascade_occurred": data["cascade"].any(),
        "first_cascade": first_cascade,
        "cascade_rate": data["cascade"].mean(),
        "incorrect_cascade_rate": data["incorrect_cascade"].mean(),
        "incorrect_cascade_ratio": incorrect_cascade_ratio,
        "informative_decisions": informative_decisions,
        "information_revelation_rate": (
            informative_decisions / len(data)
        ),
        "total_profit_loss": data["profit_loss"].sum(),
        "average_profit_loss": data["profit_loss"].mean(),
        "final_public_belief": final_belief,
        "belief_in_true_state": belief_in_true_state
    }

def calculate_dynamic_metrics(data):
    """
    Calculates market-level summary statistics
    for the dynamic stock market simulation.
    """

    fundamental_value = data["fundamental_value"].iloc[0]
    initial_price = data["initial_price"].iloc[0]
    final_price = data["market_price_after"].iloc[-1]

    # determining which private signal is correct
    if fundamental_value == HIGH_VALUE:
        correct_signal = 1
    else:
        correct_signal = -1

    # calculating realized private signal accuracy
    private_signal_accuracy = (
        data["private_signal"] == correct_signal
    ).mean()

    # calculating trading decision accuracy
    decision_accuracy = data["correct_decision"].mean()

    # identifying investors who actually trade
    trade_data = data[data["action"] != 0]

    # calculating the proportion of executed trades
    # that are profitable at the true fundamental value
    if trade_data.empty:
        trade_accuracy = None
    else:
        trade_accuracy = (
            trade_data["action"] * trade_data["true_return"] > 0
        ).mean()

    # calculating the proportion of investors who hold
    hold_rate = (data["action"] == 0).mean()

    # identifying regular and better-informed investors
    informed_data = data[data["informed"]]
    regular_data = data[~data["informed"]]

    # identifying investors participating in cascades
    cascade_data = data[data["cascade"]]

    # identifying when the first cascade begins
    if cascade_data.empty:
        first_cascade = None
        incorrect_cascade_ratio = None
    else:
        first_cascade = cascade_data["investor_id"].iloc[0]
        incorrect_cascade_ratio = (
            cascade_data["incorrect_cascade"].mean()
        )

    # keeping track of consecutive cascade decisions
    cascade_durations = []
    current_duration = 0

    # keeping track of when the first cascade ends
    first_cascade_break = None

    for i, cascade in enumerate(data["cascade"]):

        if cascade:
            current_duration += 1

        elif current_duration > 0:

            # recording the duration of the cascade
            cascade_durations.append(current_duration)

            # recording the investor who ends the first cascade
            if first_cascade_break is None:
                first_cascade_break = data["investor_id"].iloc[i]

            current_duration = 0

    # accounting for cascades that continue
    # until the end of the simulation
    if current_duration > 0:
        cascade_durations.append(current_duration)

    # calculating the longest consecutive cascade
    longest_cascade = max(cascade_durations, default=0)

    # calculating the duration of the first information cascade
    if len(cascade_durations) > 0:
        initial_cascade_duration = cascade_durations[0]
    else:
        initial_cascade_duration = 0

    # checking whether the first cascade ends
    # within the simulation period
    cascade_terminated = first_cascade_break is not None

    # identifying the first hold decision
    hold_data = data[data["action"] == 0]

    if hold_data.empty:
        first_hold = None
    else:
        first_hold = hold_data["investor_id"].iloc[0]

    # identifying informative hold decisions
    informative_holds = (
        (data["action"] == 0) & data["informative"]
    ).sum()

    # calculating cumulative market return
    cumulative_return = (
        final_price - initial_price
    ) / initial_price

    # calculating volatility per investor decision
    volatility = data["log_return"].std(ddof=0)

    # calculating the average magnitude of price changes
    mean_absolute_log_return = data["log_return"].abs().mean()

    # calculating absolute price deviations
    absolute_mispricing = data["mispricing_after"].abs()

    # calculating the reduction in absolute mispricing
    initial_mispricing = abs(
        data["mispricing_before"].iloc[0]
    )

    final_mispricing = abs(
        data["mispricing_after"].iloc[-1]
    )

    mispricing_reduction = (
        initial_mispricing - final_mispricing
    )

    # calculating the final public belief
    final_belief = data["public_belief_after"].iloc[-1]

    # determining public belief in the true state
    if fundamental_value == HIGH_VALUE:
        belief_in_true_state = final_belief
    else:
        belief_in_true_state = 1 - final_belief

    return {
        "strategy": data["strategy"].iloc[0],
        "alpha": data["alpha"].iloc[0],
        "fundamental_value": fundamental_value,
        "initial_price": initial_price,
        "final_price": final_price,
        "price_impact": data["price_impact"].iloc[0],
        "threshold": data["threshold"].iloc[0],
        "num_investors": len(data),
        "signal_accuracy": data["signal_accuracy"].mean(),
        "regular_accuracy": data["regular_accuracy"].iloc[0],
        "informed_accuracy": data["informed_accuracy"].iloc[0],
        "num_informed": len(informed_data),
        "informed_proportion": data["informed"].mean(),
        "private_signal_accuracy": private_signal_accuracy,
        "num_buys": (data["action"] == 1).sum(),
        "num_sells": (data["action"] == -1).sum(),
        "num_holds": (data["action"] == 0).sum(),
        "decision_accuracy": decision_accuracy,
        "trade_accuracy": trade_accuracy,
        "hold_rate": hold_rate,
        "regular_decision_accuracy": (
            regular_data["correct_decision"].mean()
        ),
        "informed_decision_accuracy": (
            informed_data["correct_decision"].mean()
        ),
        "cascade_occurred": data["cascade"].any(),
        "first_cascade": first_cascade,
        "first_cascade_break": first_cascade_break,
        "initial_cascade_duration": initial_cascade_duration,
        "cascade_terminated": cascade_terminated,
        "num_cascades": len(cascade_durations),
        "longest_cascade": longest_cascade,
        "cascade_rate": data["cascade"].mean(),
        "incorrect_cascade_rate": data["incorrect_cascade"].mean(),
        "incorrect_cascade_ratio": incorrect_cascade_ratio,
        "first_hold": first_hold,
        "informative_holds": informative_holds,
        "noninformative_holds": data["noninformative_hold"].sum(),
        "signal_independence_rate": (
            data["signal_independent"].mean()
        ),
        "informative_decisions": data["informative"].sum(),
        "information_revelation_rate": data["informative"].mean(),
        "cumulative_return": cumulative_return,
        "volatility": volatility,
        "mean_absolute_log_return": mean_absolute_log_return,
        "initial_mispricing": initial_mispricing,
        "final_mispricing": final_mispricing,
        "mean_absolute_mispricing": absolute_mispricing.mean(),
        "max_absolute_mispricing": absolute_mispricing.max(),
        "mispricing_reduction": mispricing_reduction,
        "total_profit_loss": data["profit_loss"].sum(),
        "average_profit_loss": data["profit_loss"].mean(),
        "final_public_belief": final_belief,
        "belief_in_true_state": belief_in_true_state
    }