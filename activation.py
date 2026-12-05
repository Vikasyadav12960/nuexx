import numpy as np


def relu(x):
    """Return the positive part of each value."""
    return np.maximum(0, x)


def sigmoid(x):
    """Compute the logistic function without overflow on large inputs."""
    x = np.asarray(x, dtype=float)
    return np.exp(-np.logaddexp(0, -x))


if __name__ == "__main__":
    outputs = np.array([-3.0, 2.0, -1.0, 5.0, 0.5])
    print("Before activation:", outputs)
    print("After ReLU:", relu(outputs))
    print("After sigmoid:", sigmoid(outputs))
