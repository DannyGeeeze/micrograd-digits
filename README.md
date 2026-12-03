# micrograd-digits

A neural network built **from scratch** in Python (no PyTorch, no TensorFlow) that learns to recognize handwritten digits, with a browser-based drawing pad for training it and testing it on your own handwriting.

<!-- Add a screenshot of Digit Lab here: save it as docs/screenshot.png, then remove these comment markers:
![Digit Lab: drawing a digit and watching the network guess](docs/screenshot.png)
-->

## What it does

- **Builds automatic differentiation by hand.** A `Value` class tracks every operation (`+`, `*`, `**`, `tanh`) in a computation graph, and `backward()` applies the chain rule through the whole graph to compute gradients.
- **Builds a neural network on top of it.** `Neuron`, `Layer`, and `MLP` classes form a 196 → 16 → 10 network, one output per digit.
- **Trains it with gradient descent** on [MNIST](https://en.wikipedia.org/wiki/MNIST_database), the classic dataset of 70,000 handwritten digits.
- **Lets you draw your own digits** in the browser, see the network's guess and all 10 output neurons update live, and teach it your handwriting when it's wrong.

## How it works

```
digit-lab.html  ──requests──▶  server.py  ──uses──▶  micrograd_digits.py
(draw, display)   ◀──answers──  (go-between)          (Value, MLP, MNIST data)
```

| File | Role |
|---|---|
| `micrograd_digits.py` | The autograd engine, the network, MNIST loading, and a basic training loop |
| `server.py` | A small Python web server that trains the network and answers predictions for the page |
| `digit-lab.html` | The frontend: drawing pad, loss chart, accuracy, and "teach it" buttons |

**Preprocessing.** MNIST images are 28×28 pixels. To keep training fast enough in pure Python, each 2×2 block is averaged, giving 14×14 = 196 inputs. Drawings from the page go through the same steps MNIST used: the digit is fit into a 20×20 box, centered by its center of mass in a 28×28 frame, then downsampled to 14×14.

**Training.** Outputs use `tanh`, with targets of +1 for the correct digit and −1 for the other nine. The loss is squared error, averaged over a random mini-batch of images each step. The prediction is the output neuron with the highest value (argmax).

## Run it

Requires Python 3.

```bash
pip install -r requirements.txt

# Option 1: train in the terminal and print train/test accuracy
python3 micrograd_digits.py

# Option 2: the drawing pad
python3 server.py
# then open http://localhost:8000
```

The first run downloads MNIST (about 15 MB), which can take a minute. After that it's cached.

## What I learned

- **Backprop is the chain rule, applied over and over.** Writing each `_backward` by hand made gradients concrete. One early bug used `=` instead of `+=`, so when a value fed into several places, only the last gradient survived and the network couldn't learn.
- **Weight initialization matters.** With starting weights between −1 and +1, neurons summing hundreds of inputs started deep in tanh's flat region, where the gradient (1 − tanh²) is nearly zero, and learning stalled. Scaling weights by 1/√(inputs) fixed it.
- **More training isn't the same as more learning.** On a tiny training set, the network kept lowering its training loss while test accuracy stopped improving: it was memorizing instead of generalizing. More data helped far more than more steps.
- **Why PyTorch uses tensors.** micrograd creates one Python object for every number, so each training step takes about a second. That slowness is exactly what tensor libraries solve.

## Results

<!-- Fill this in from your own runs, for example:
| Training images | Steps | Train accuracy | Test accuracy |
|---|---|---|---|
| 1000 | 100 | ?% | ?% |
-->

## Credits

- Based on Andrej Karpathy's [micrograd](https://github.com/karpathy/micrograd) and his video [*The spelled-out intro to neural networks and backpropagation*](https://www.youtube.com/watch?v=VMj-3S1tku0). I rewrote the engine myself while following along, then extended it to classify digits.
- The web interface (`server.py` and `digit-lab.html`) was built with help from Claude, an AI assistant.
