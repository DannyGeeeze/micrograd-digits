# micrograd-digits

A handwritten-digit classifier built from scratch in plain Python, following Andrej
Karpathy's [micrograd](https://www.youtube.com/watch?v=VMj-3S1tku0) series.

**Written by hand, without AI.** The autograd engine and the network were typed out while
working through the series — none of that is generated, which is the whole point of the
exercise. For the record: later fixes to the training loop, and this README, were
AI-assisted.

There is also no machine learning framework: no PyTorch, no TensorFlow, not even NumPy for
the maths. `scikit-learn` appears exactly once, to download MNIST.

## What's in it

**A scalar autograd engine.** `Value` wraps a single number and remembers the operation
that produced it and the operands it came from, so a calculation builds a graph as it runs.
Each operation defines its own local derivative in a `_backward` closure — addition passes
the gradient straight through, multiplication swaps the operands, `tanh` contributes
`1 - tanh²`. Calling `.backward()` topologically sorts the graph and walks it in reverse,
accumulating gradients by the chain rule. Gradients accumulate with `+=` rather than
overwrite, which is what makes a value used more than once come out right.

**A multilayer perceptron.** `Neuron` → `Layer` → `MLP`, sized 196 → 16 → 10. Every weight
and bias is its own `Value`, so backpropagation falls out of the engine above rather than
being written separately.

**The data.** MNIST's 28×28 images are mean-pooled 2×2 down to 14×14 — 196 inputs instead
of 784, which matters a lot when every pixel becomes a scalar in the graph — and scaled to
0–1. Each label becomes a vector of ten targets, `+1` for the correct digit and `-1` for
the rest, to suit the `tanh` outputs.

**Training.** Mini-batch stochastic gradient descent under a squared-error loss. Full batch
is not practical here: the engine works one scalar at a time, so a pass over 1000 images
costs roughly 1000 forward passes, and 200 full epochs would run for hours. Each step
samples a batch of 16 instead. The loss is averaged over the batch rather than summed, so
the gradient stays the same size whatever `BATCH` is set to and the learning rate does not
have to be retuned alongside it.

## Running it

```sh
pip install scikit-learn
python3 micgrograd-digits.py
```

The first run downloads MNIST (~15 MB) and caches it. Training prints the loss every 20
steps, then reports accuracy on the training images and on 500 digits the network has never
seen. Expect it to take several minutes — pure-Python scalar autograd is slow by design
here, since the point is to see every operation rather than to go fast.

With the defaults below, a run finishes at roughly:

```
train: 449 / 500
test:  407 / 500
```

That's about 81% on unseen digits from a 16-neuron hidden layer and 400 gradient steps.
The gap between the two lines is the network fitting its training set a little harder than
it generalises, which more training images or fewer steps would narrow.

## Knobs

All at the top of the file:

| | |
|---|---|
| `TRAIN_N` | images to learn from (1000) |
| `TEST_N` | held-out images for the accuracy report (500) |
| `BATCH` | examples per gradient step (16) |
| `STEPS` | gradient steps (400) |
| `LR` | learning rate (0.05) |

Runtime scales with `BATCH × STEPS`, not with `TRAIN_N` — a larger training pool costs
nothing per step, it just means the batches are drawn from more variety.
