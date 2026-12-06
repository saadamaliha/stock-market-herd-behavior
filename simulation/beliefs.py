def update_belief(q, p, signal):
    """
    Calculates the probability that the stock is in
    the high-value state using Bayes' Rule.

    q: public belief before receiving private information
    p: accuracy of private information
    signal: 1 for bullish and -1 for bearish
    """

    # determining the probability of receiving the
    # private signal under each possible state
    if signal == 1:

        likelihood_high = p
        likelihood_low = 1 - p

    elif signal == -1:

        likelihood_high = 1 - p
        likelihood_low = p

    else:

        raise ValueError("Invalid private signal.")

    # calculating the joint probability of the stock
    # being in the high-value state and receiving the signal
    numerator = likelihood_high * q

    # calculating the overall probability of receiving
    # the signal under both possible states
    denominator = (
        likelihood_high * q +
        likelihood_low * (1 - q)
    )

    # applying bayes' rule to calculate the investor's
    # updated belief after receiving private information
    return numerator / denominator

def independent_belief(p, signal):
    """
    Calculates the investor's belief based solely
    on their private information.
    """

    # since independent investors do not consider
    # previous trading decisions, their prior
    # probability is always 0.5
    return update_belief(0.5, p, signal)

def herd_belief(p, signal, sentiment, alpha):
    """
    Calculates the belief score of a herd investor.
    """

    # calculating the investor's belief based
    # solely on their private information
    private = independent_belief(p, signal)

    # relying on private information when no
    # previous directional decisions are available
    if sentiment is None:
        return private

    # taking a weighted average of private information
    # and previous investors' trading decisions
    belief = (
        (1 - alpha) * private +
        alpha * sentiment
    )

    return belief

def update_public_belief(q, p, action, bullish_action, bearish_action):
    """
    Updates public belief based on the information
    revealed through an investor's trading decision.
    """

    # checking whether the investor makes the same
    # decision regardless of their private signal
    if bullish_action == bearish_action:

        # since the investor's decision does not reveal
        # any new information, public belief remains unchanged
        return q

    # if different signals produce different decisions,
    # we can infer the investor's private signal
    # by observing their actual trading decision
    if action == bullish_action:

        inferred_signal = 1

    elif action == bearish_action:

        inferred_signal = -1

    else:

        raise ValueError("Invalid trading decision.")

    # updating public belief using the private
    # signal inferred from the investor's decision
    return update_belief(q, p, inferred_signal)

if __name__ == "__main__":

    # case 1: investor receives a bullish signal
    # with no previous information
    print(
        "Case 1:",
        update_belief(0.5, 0.7, 1)
    )

    # case 2: investor receives a bearish signal
    # with no previous information
    print(
        "Case 2:",
        update_belief(0.5, 0.7, -1)
    )

    # case 3: public information and private information
    # both suggest that the stock is in the high-value state
    print(
        "Case 3:",
        update_belief(0.7, 0.7, 1)
    )

    # case 4: public information and private information
    # contradict each other
    print(
        "Case 4:",
        update_belief(0.7, 0.7, -1)
    )

    # case 5: investor receives a bearish signal
    # but public information strongly suggests a high value
    print(
        "Case 5:",
        update_belief(0.85, 0.7, -1)
    )

        # testing independent investors
    print("\nIndependent Investors:")

    print(
        "Bullish signal:",
        independent_belief(0.7, 1)
    )

    print(
        "Bearish signal:",
        independent_belief(0.7, -1)
    )

    # testing herd investors with different
    # levels of social influence
    print("\nHerd Investors:")

    for alpha in [0, 0.25, 0.5, 0.75, 1]:

        belief = herd_belief(
            p=0.7,
            signal=-1,
            sentiment=0.8,
            alpha=alpha
        )

        print(
            "Alpha:", alpha,
            "Belief:", round(belief, 4)
        )
    
    print("\nTesting Public Belief Updating:")

    # testing both informative and non-informative
    # trading decisions
    test_cases = [

        # investor reveals a bullish signal
        (0.5, 0.7, 1, 1, -1),

        # investor reveals another bullish signal
        (0.7, 0.7, 1, 1, -1),

        # investor buys regardless of private information
        (0.8448275862068965, 0.7, 1, 1, 1),

        # investor reveals a bearish signal
        (0.7, 0.7, -1, 1, -1),

        # investor sells regardless of private information
        (0.1, 0.7, -1, -1, -1)

    ]

    for i, case in enumerate(test_cases):

        updated_belief = update_public_belief(*case)

        print(
            "Case", i + 1,
            "Updated public belief:",
            round(updated_belief, 4)
        )   