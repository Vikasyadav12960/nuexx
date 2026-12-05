# Nuexx

Train a two-layer neural network from scratch with Python and NumPy. The example learns XOR, which returns 1 when exactly one of its two inputs is 1.

## Run the example

In a Python environment with NumPy support, run:

```sh
python -m pip install -r requirements.txt
python network.py
python network.py 1 0
python -m unittest -v
```

The first command that runs `network.py` prints predictions for all four inputs. Passing two bits prints one prediction. Training runs locally with a fixed seed each time.

## Follow the math

[network.py](network.py) computes a dense hidden layer with four tanh units, applies the logistic output in [activation.py](activation.py), and updates both layers by backpropagation and gradient descent. The tests check the entire four-row truth table. This measures fit to the training examples.

For a smaller example, run [neuron.py](neuron.py) for a weighted sum, [layer.py](layer.py) for a three-neuron ReLU layer, or [loss.py](loss.py) for mean squared error. Trading-strategy research was a separate idea in the original roadmap and has no dataset or evaluated model in this repository.

## Contributing

Keep each commit focused on one logical change. Include the tests and documentation that explain that change in the same commit.
