import math
import random
from sklearn.datasets import fetch_openml

mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")
X = mnist.data.reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4)).reshape(-1, 196) / 255.0 # 70,000 images × 784 pixels, scaled from 0–255 to 0–1
y = mnist.target.astype(int)    # labels come in as text like "7", so convert to numbers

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
    # topological sort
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


class Neuron:

    def __init__(self, nin):
        self.w = self.w = [Value(random.uniform(-1, 1) / math.sqrt(nin)) for _ in range(nin)]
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

# MNIST rows 0..TRAIN_N are what we learn from; the next TEST_N are held back so the
# accuracy below is measured on digits the network has never been shown.
TRAIN_N = 1000
TEST_N = 500
BATCH = 16      # examples per gradient step
STEPS = 400     # gradient steps
LR = 0.05

random.seed(1337)

xs = [X[i].tolist() for i in range(TRAIN_N)]
ys = [int(y[i]) for i in range(TRAIN_N)]
xs_test = [X[i].tolist() for i in range(TRAIN_N, TRAIN_N + TEST_N)]
ys_test = [int(y[i]) for i in range(TRAIN_N, TRAIN_N + TEST_N)]

n = MLP(196, [16, 10])

def make_target(label):
    target = []
    for d in range(10):
        if d == label:
            target.append(1.0)
        else:
            target.append(-1.0)
    return target


def predict(x):
    outputs = n(x)
    best = 0
    for i in range(10):
        if outputs[i].data > outputs[best].data:
            best = i
    return best


def accuracy(inputs, labels):
    correct = 0
    for x, label in zip(inputs, labels):
        if predict(x) == label:
            correct += 1
    return correct


if __name__ == "__main__":
    # Full batch over 1000 images would mean 1000 forward passes per step, and this
    # autograd works one scalar at a time — so each step samples a small batch
    # instead. The loss is averaged over the batch, which keeps the gradient the same
    # size whatever BATCH is set to, so LR does not have to be retuned alongside it.
    for k in range(STEPS):
        batch = random.sample(range(TRAIN_N), BATCH)

        # forward pass
        loss = Value(0.0)
        for i in batch:
            target = make_target(ys[i])
            for out, t in zip(n(xs[i]), target):
                loss += (out - t)**2
        loss = loss * (1.0 / BATCH)

        # backward pass
        for p in n.parameters():
            p.grad = 0.0
        loss.backward()

        # update
        for p in n.parameters():
            p.data += -LR * p.grad

        if k % 20 == 0 or k == STEPS - 1:
            print(f"step {k:4d}  loss {loss.data:.4f}")

    train_hits = accuracy(xs[:TEST_N], ys[:TEST_N])
    test_hits = accuracy(xs_test, ys_test)
    print(f"train: {train_hits} / {TEST_N}")
    print(f"test:  {test_hits} / {TEST_N}")
