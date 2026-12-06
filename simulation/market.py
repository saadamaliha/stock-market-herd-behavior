import numpy as np

INITIAL_PRICE = 100
HIGH_VALUE = 120
LOW_VALUE = 80


def generate_fundamental_value(rng):

    # assuming that the stock is equally likely
    # to be in the high-value or low-value state
    value = rng.choice([HIGH_VALUE, LOW_VALUE])

    return int(value)


def generate_accuracies(
    n,
    regular_accuracy,
    informed_accuracy,
    informed_proportion,
    rng
):
    """
    Assigns individual signal accuracies to investors
    based on their information quality.
    """

    # determining the number of better-informed investors
    num_informed = round(n * informed_proportion)

    # determining the number of regular investors
    num_regular = n - num_informed

    # assigning signal accuracies to both investor types
    accuracies = (
        [regular_accuracy] * num_regular +
        [informed_accuracy] * num_informed
    )

    # shuffling so that better-informed investors
    # can appear at different positions in the market
    rng.shuffle(accuracies)

    return accuracies


def generate_signals(fundamental_value, n, p, rng):

    # determining the correct private signal
    # based on the true fundamental value
    if fundamental_value == HIGH_VALUE:
        correct_signal = 1
    else:
        correct_signal = -1

    # if all investors have the same signal accuracy,
    # assigning that accuracy to every investor
    if np.isscalar(p):
        accuracies = [p] * n
    else:
        accuracies = p

    # making sure each investor has a signal accuracy
    if len(accuracies) != n:
        raise ValueError("Expected one accuracy per investor.")

    signals = []

    for i in range(n):

        # generating private information based on
        # each investor's individual signal accuracy
        if rng.random() < accuracies[i]:
            signal = correct_signal
        else:
            signal = -correct_signal

        signals.append(signal)

    return signals

def update_price(price, action, price_impact):
    """
    Updates the market price based on the
    investor's trading decision.
    """

    # calculating the new price using
    # our exponential price impact model
    new_price = price * np.exp(price_impact * action)

    return new_price

if __name__ == "__main__":

    rng = np.random.default_rng(42)

    # testing fundamental value generation
    fundamental_value = generate_fundamental_value(rng)

    print("Fundamental value:", fundamental_value)

    # testing homogeneous private signal generation
    signals = generate_signals(
        fundamental_value,
        n=10,
        p=0.7,
        rng=rng
    )

    print("Private signals:", signals)

    # testing whether realized signal accuracy
    # approaches the assumed signal accuracy
    test_signals = generate_signals(
        HIGH_VALUE,
        n=10000,
        p=0.7,
        rng=rng
    )

    observed_accuracy = test_signals.count(1) / len(test_signals)

    print("Expected signal accuracy:", 0.7)
    print("Observed signal accuracy:", observed_accuracy)

    # testing asymmetric information
    print("\nTesting Asymmetric Information:")

    accuracies = generate_accuracies(
        n=10,
        regular_accuracy=0.7,
        informed_accuracy=0.9,
        informed_proportion=0.3,
        rng=rng
    )

    print("Investor accuracies:", accuracies)

    print("Number of regular investors:",
          accuracies.count(0.7))

    print("Number of informed investors:",
          accuracies.count(0.9))

    # generating private signals using
    # individual signal accuracies
    signals = generate_signals(
        HIGH_VALUE,
        10,
        accuracies,
        rng
    )

    print("Private signals:", signals)