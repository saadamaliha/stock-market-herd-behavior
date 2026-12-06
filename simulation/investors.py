import math

from simulation.beliefs import (
    update_belief,
    independent_belief,
    herd_belief
)

from simulation.market import (
    HIGH_VALUE,
    LOW_VALUE,
    INITIAL_PRICE
)


def get_belief(strategy, q, p, signal, sentiment, alpha):
    """
    Calculates the investor's belief based on
    their decision-making strategy.
    """

    # independent investors only consider
    # their own private information
    if strategy == "independent":

        return independent_belief(p, signal)

    # bayesian investors consider both public
    # information and their private signal
    elif strategy == "bayesian":

        return update_belief(q, p, signal)

    # herd investors assign a certain weight
    # to previous trading decisions
    elif strategy == "herd":

        return herd_belief(
            p, signal, sentiment, alpha
        )

    else:

        raise ValueError("Invalid investor strategy.")

def estimate_value(belief):
    """
    Calculates the investor's estimated fundamental
    value based on their belief about the stock.
    """

    # taking a weighted average of the two possible
    # fundamental values based on the investor's belief
    estimated_value = (
        belief * HIGH_VALUE +
        (1 - belief) * LOW_VALUE
    )

    return estimated_value

def get_decision(belief, signal):
    """
    Determines whether the investor buys or sells
    the stock in our fixed-price model.

    1 represents buying
    -1 represents selling
    """

    estimated_value = estimate_value(belief)

    # if the estimated value is equal to the market
    # price, the investor is indifferent between
    # buying and selling

    # resolving ties using the investor's private signal
    # using isclose to account for floating point errors
    if math.isclose(
        estimated_value,
        INITIAL_PRICE,
        rel_tol=0,
        abs_tol=1e-9
    ):

        return signal

    # buying if the investor believes the stock
    # is worth more than its current market price
    elif estimated_value > INITIAL_PRICE:

        return 1

    # selling if the investor believes the stock
    # is worth less than its current market price
    else:

        return -1

def hypothetical_decisions(strategy, q, p, sentiment, alpha):
    """
    Calculates what an investor would do under
    both possible private signals.
    """

    # calculating the investor's belief assuming
    # they received a bullish signal
    bullish_belief = get_belief(
        strategy, q, p, 1, sentiment, alpha
    )

    # determining their trading decision
    # under a bullish signal
    bullish_action = get_decision(
        bullish_belief, 1
    )

    # calculating the same investor's belief assuming
    # they received a bearish signal instead
    bearish_belief = get_belief(
        strategy, q, p, -1, sentiment, alpha
    )

    # determining their trading decision
    # under a bearish signal
    bearish_action = get_decision(
        bearish_belief, -1
    )

    return bullish_action, bearish_action

def detect_cascade(bullish_action, bearish_action):
    """
    Checks whether an investor's trading decision
    is independent of their private signal.
    """

    # if both private signals produce the same action,
    # the investor's decision does not reveal
    # any additional private information
    return bullish_action == bearish_action

def calculate_expected_return(belief, price):
    """
    Calculates the investor's estimated return
    based on their valuation and the market price.
    """

    estimated_value = estimate_value(belief)

    # calculating the percentage difference between
    # estimated fundamental value and market price
    expected_return = (estimated_value - price) / price

    return expected_return


def get_dynamic_decision(belief, price, threshold):
    """
    Determines whether an investor buys,
    sells, or holds the stock.
    """

    expected_return = calculate_expected_return(
        belief, price
    )

    # buying if the expected return exceeds
    # the minimum trading threshold
    if expected_return > threshold:
        return 1

    # selling if the expected return is sufficiently negative
    elif expected_return < -threshold:
        return -1

    # holding if the expected return is too small
    else:
        return 0


def dynamic_hypothetical_decisions(
    strategy,
    q,
    p,
    sentiment,
    alpha,
    price,
    threshold
):
    """
    Calculates hypothetical trading decisions
    under both possible private signals,
    accounting for the current market price.
    """

    # calculating belief under a bullish signal
    bullish_belief = get_belief(
        strategy, q, p, 1, sentiment, alpha
    )

    # calculating belief under a bearish signal
    bearish_belief = get_belief(
        strategy, q, p, -1, sentiment, alpha
    )

    # determining hypothetical trading decisions
    # at the same current market price
    bullish_action = get_dynamic_decision(
        bullish_belief, price, threshold
    )

    bearish_action = get_dynamic_decision(
        bearish_belief, price, threshold
    )

    return bullish_action, bearish_action

def detect_dynamic_cascade(
    bullish_action,
    bearish_action,
    p,
    price,
    threshold
):
    """
    Checks whether a signal-independent buy or sell
    decision is driven by social information.
    """

    # checking whether private information
    # still influences the investor's decision
    if bullish_action != bearish_action:
        return False

    # distinguishing non-informative hold decisions
    # from directional information cascades
    if bullish_action == 0:
        return False

    # calculating what an independent investor
    # would do under the same market conditions
    independent_bullish = get_dynamic_decision(
        independent_belief(p, 1),
        price,
        threshold
    )

    independent_bearish = get_dynamic_decision(
        independent_belief(p, -1),
        price,
        threshold
    )

    # checking whether the same signal-independent
    # decision would occur without social information
    if (
        independent_bullish == bullish_action
        and independent_bearish == bearish_action
    ):
        return False

    return True

if __name__ == "__main__":

    # testing the three investor strategies under
    # the same public and private information
    strategies = ["independent", "bayesian", "herd"]

    for strategy in strategies:

        belief = get_belief(
            strategy=strategy,
            q=0.85,
            p=0.7,
            signal=-1,
            sentiment=0.8,
            alpha=0.5
        )

        value = estimate_value(belief)
        action = get_decision(belief, signal=-1)

        print("\nStrategy:", strategy)
        print("Belief:", round(belief, 4))
        print("Estimated value:", round(value, 2))
        print("Action:", "Buy" if action == 1 else "Sell")

    # testing cascade detection separately
    print("\nTesting Information Cascade Detection:")

    for q in [0.1, 0.3, 0.5, 0.7, 0.85]:

        bullish_action, bearish_action = hypothetical_decisions(
            strategy="bayesian",
            q=q,
            p=0.7,
            sentiment=0.5,
            alpha=0.5
        )

        cascade = detect_cascade(
            bullish_action,
            bearish_action
        )

        print("\nPublic belief:", q)

        print(
            "Action if bullish:",
            "Buy" if bullish_action == 1 else "Sell"
        )

        print(
            "Action if bearish:",
            "Buy" if bearish_action == 1 else "Sell"
        )

        print("Cascade:", cascade)