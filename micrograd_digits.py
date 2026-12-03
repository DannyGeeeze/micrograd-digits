"""
micrograd_digits.py: a tiny automatic-differentiation engine and neural network,
written from scratch, trained to recognize handwritten digits (MNIST).

Run it directly to train on a small batch and print accuracy:
    python3 micrograd_digits.py
Or run server.py to train and test it from a drawing pad in the browser.
"""

import math
import random
from sklearn.datasets import fetch_openml

mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")
# 70,000 images of 28×28 pixels. Average each 2×2 block down to 14×14 (196 inputs)
# to keep training fast, and scale brightness from 0–255 to 0–1.
X = mnist.data.reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4)).reshape(-1, 196) / 255.0
y = mnist.target.astype(int)    # labels come in as text like "7", so convert to numbers


# ---------------------------------------------------------------------------
# The autograd engine: each Value remembers how it was made, so backward()
# can apply the chain rule through the whole computation.
# ---------------------------------------------------------------------------

class Value:
    def __init__(self, data, _children=(), _op = '', label = ''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __repr__(self):
        return f"Value(data={self.data})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward

        return out

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward

        return out

    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other)

    def __pow__(self, other):
        assert isinstance(other, (int, float))
        out = Value(self.data**other, (self, ), f"**{other}")

        def _backward():
            self.grad += other * self.data**(other - 1.0) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        x = self.data
        t = (math.exp(2 * x) - 1) / (math.exp(2 * x) + 1)
        out = Value(t, (self, ), "tanh")

        def _backward():
            self.grad += (1 - t**2) * out.grad
        out._backward = _backward

        return out

    def backward(self):
        # topological sort: order the nodes so each one comes after its inputs
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()


# ---------------------------------------------------------------------------
# The network: Neuron -> Layer -> MLP
# ---------------------------------------------------------------------------

class Neuron:
    def __init__(self, nin):
        # Scale starting weights by 1/sqrt(inputs) so neurons don't start saturated in tanh
        self.w = [Value(random.uniform(-1, 1) / math.sqrt(nin)) for _ in range(nin)]
        self.b = Value(random.uniform(-1,1))

    def __call__(self, x):
        act = sum((wi*xi for wi, xi in zip(self.w, x)), self.b)
        out = act.tanh()
        return out

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, nin, nout):
        self.neurons = [Neuron(nin) for _ in range(nout)]

    def __call__(self, x):
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs

    def parameters(self):
        return [p for neuron in self.neurons for p in neuron.parameters()]


class MLP:
    def __init__(self, nin, nouts):
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i+1]) for i in range(len(nouts))]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]


# ---------------------------------------------------------------------------
# Training data and targets
# ---------------------------------------------------------------------------

xs = []  # inputs: each a list of 196 pixel values
ys = []  # labels: 0–9
for i in range(20):
    xs.append(X[i].tolist())
    ys.append(int(y[i]))
n = MLP(196, [16, 10])  # 196 inputs -> 16 hidden neurons -> 10 outputs (one per digit)


def make_target(label):
    """+1 for the correct digit's output neuron, -1 for the other nine (tanh's range)."""
    target = []
    for d in range(10):
        if d == label:
            target.append(1.0)
        else:
            target.append(-1.0)
    return target


if __name__ == "__main__":
    for k in range(200):
        # forward pass: squared-error loss over all outputs of all images
        ypred = [n(x) for x in xs]
        loss = Value(0.0)
        for label, outputs in zip(ys, ypred):
            target = make_target(label)
            for out, t in zip(outputs, target):
                loss += (out - t)**2

        # backward pass
        for p in n.parameters():
            p.grad = 0.0
        loss.backward()

        # update
        for p in n.parameters():
            p.data += -0.01 * p.grad

        print(k, loss.data)

    def predict(x):
        """The predicted digit is the output neuron with the highest value (argmax)."""
        outputs = n(x)
        best = 0
        for i in range(10):
            if outputs[i].data > outputs[best].data:
                best = i
        return best

    correct = 0
    for x, label in zip(xs, ys):
        if predict(x) == label:
            correct += 1
    print("train:", correct, "/", len(xs))

    # Test on images from MNIST's official test set (60,000+), never seen in training
    correct = 0
    for i in range(60000, 60100):
        if predict(X[i].tolist()) == int(y[i]):
            correct += 1
    print("test:", correct, "/ 100")