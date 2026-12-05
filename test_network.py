import unittest
import numpy as np

from activation import sigmoid
from network import INPUTS, TARGETS, predict, train


class NetworkTests(unittest.TestCase):
    def test_truth_table(self):
        probabilities = predict(INPUTS, *train())
        np.testing.assert_array_equal(probabilities >= 0.5, TARGETS)
        self.assertLess(np.max(np.abs(probabilities - TARGETS)), 0.05)

    def test_extreme_inputs(self):
        with np.errstate(over="raise"):
            np.testing.assert_allclose(sigmoid([-1000, 0, 1000]), [0, 0.5, 1])
