"""Train a small, reproducible XOR classifier using only NumPy."""

import argparse
import numpy as np

from activation import sigmoid

INPUTS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
TARGETS = np.array([[0], [1], [1], [0]], dtype=float)


def predict(inputs, w1, b1, w2, b2):
    hidden = np.tanh(inputs @ w1 + b1)
    return sigmoid(hidden @ w2 + b2)


def train():
    rng = np.random.default_rng(7)
    w1 = rng.normal(size=(2, 4))
    b1 = np.zeros(4)
    w2 = rng.normal(size=(4, 1))
    b2 = np.zeros(1)
    for _ in range(3000):
        hidden = np.tanh(INPUTS @ w1 + b1)
        output = sigmoid(hidden @ w2 + b2)
        # Mean binary cross-entropy differentiated through the output sigmoid.
        delta = (output - TARGETS) / len(INPUTS)
        hidden_delta = (delta @ w2.T) * (1 - hidden ** 2)
        w2 -= 0.3 * hidden.T @ delta
        b2 -= 0.3 * delta.sum(axis=0)
        w1 -= 0.3 * INPUTS.T @ hidden_delta
        b1 -= 0.3 * hidden_delta.sum(axis=0)
    return w1, b1, w2, b2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bits", nargs="*", type=int, metavar="BIT")
    # Accept either no arguments (truth table) or two bits (one prediction).
    args = parser.parse_args()
    if len(args.bits) not in (0, 2) or any(bit not in (0, 1) for bit in args.bits):
        parser.error("supply two bits or run without arguments for the truth table")
    inputs = np.array([args.bits], dtype=float) if args.bits else INPUTS
    for pair, probability in zip(inputs, predict(inputs, *train()).ravel()):
        print(f"{int(pair[0])} XOR {int(pair[1])} = {int(probability >= 0.5)}  (p={probability:.4f})")


if __name__ == "__main__":
    main()
