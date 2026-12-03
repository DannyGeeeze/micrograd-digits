"""
server.py: connects digit-lab.html to the network in micrograd_digits.py.

    python3 server.py
Then open http://localhost:8000 in your browser.

All the neural network work (building the network, forward pass, loss,
backward pass, updates) uses Value, MLP, and make_target from
micrograd_digits.py. This file only handles talking to the web page.
"""

import json
import math
import os
import random
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "digit-lab.html")
PORT = 8000

# backward() walks the graph recursively, and with a batch of images the
# graph gets deep, so give Python more room than its default limit of 1000.
sys.setrecursionlimit(20000)

import micrograd_digits as mg  # loads MNIST and the network classes

Value, MLP, make_target = mg.Value, mg.MLP, mg.make_target

# MNIST is huge (70,000 images), and turning all of it into Python lists would
# use hundreds of MB of memory. So only convert the slices we actually use:
# the first 5,000 training images and 1,000 images from the official test set
# (images 60,000+), which training never touches.
TRAIN_MAX = 5000
X = mg.X[:TRAIN_MAX].tolist()
Y = [int(v) for v in mg.y[:TRAIN_MAX]]
TEST_X = mg.X[60000:61000].tolist()
TEST_Y = [int(v) for v in mg.y[60000:61000]]
N_INPUTS = len(X[0])                 # 196 for 14×14 images


class Lab:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = False
        self.stop_requested = False
        self.custom = []             # drawings taught from the page: (x, label)
        self.reset("scaled")

    def reset(self, init):
        self.n = MLP(N_INPUTS, [16, 10])
        if init == "scaled":
            # Redraw every weight between ±1/sqrt(inputs), so fewer neurons start
            # saturated in tanh's flat region.
            for layer in self.n.layers:
                for neuron in layer.neurons:
                    s = 1 / math.sqrt(len(neuron.w))
                    for p in neuron.parameters():
                        p.data = random.uniform(-s, s)
        self.init = init
        self.step = 0
        self.losses = []
        self.train_acc = None
        self.test_acc = None

    def train_step(self, n_train, lr, batch_size):
        b = min(n_train, batch_size)
        if n_train <= batch_size:
            idx = list(range(n_train))
        else:
            idx = random.sample(range(n_train), b)
        batch = [(X[i], Y[i]) for i in idx] + self.custom

        # forward pass
        loss = Value(0.0)
        for x, label in batch:
            outputs = self.n(x)
            target = make_target(label)
            for out, t in zip(outputs, target):
                loss += (out - t) ** 2
        loss = loss * (1.0 / len(batch))   # average, so one learning rate fits any batch size

        # backward pass
        for p in self.n.parameters():
            p.grad = 0.0
        loss.backward()

        # update
        for p in self.n.parameters():
            p.data += -lr * p.grad
        return loss.data

    def outputs(self, x):
        # Same math as the network's forward pass, using the trained weights
        # stored in the Value objects, but with plain numbers so it's fast
        # enough to check hundreds of images or keep up with live drawing.
        for layer in self.n.layers:
            x = [math.tanh(sum(w.data * xi for w, xi in zip(nr.w, x)) + nr.b.data)
                 for nr in layer.neurons]
        return x

    def predict(self, x):
        out = self.outputs(x)
        return out.index(max(out))

    def accuracy(self, xs, ys):
        return sum(self.predict(x) == label for x, label in zip(xs, ys)) / len(xs)

    def train(self, n_train, steps, lr, batch_size):
        try:
            for _ in range(steps):
                if self.stop_requested:
                    break
                with self.lock:
                    loss = self.train_step(n_train, lr, batch_size)
                    self.step += 1
                    self.losses.append(loss if math.isfinite(loss) else None)
            with self.lock:
                self.train_acc = self.accuracy(X[:n_train], Y[:n_train])
                self.test_acc = self.accuracy(TEST_X, TEST_Y)
        finally:
            self.running = False


lab = Lab()


class Handler(BaseHTTPRequestHandler):
    def send_json(self, data, code=200):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        length = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        if self.path in ("/", "/index.html", "/digit-lab.html"):
            with open(PAGE, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/status":
            self.send_json({
                "running": lab.running, "step": lab.step, "losses": lab.losses,
                "train_acc": lab.train_acc, "test_acc": lab.test_acc,
                "custom": len(lab.custom), "init": lab.init,
            })
        else:
            self.send_json({"error": "not found"}, 404)

    def do_POST(self):
        data = self.read_json()
        if self.path == "/train":
            if lab.running:
                return self.send_json({"error": "already training"}, 409)
            lab.running, lab.stop_requested = True, False
            args = (min(int(data["n_train"]), TRAIN_MAX), int(data["steps"]), float(data["lr"]), int(data["batch"]))
            threading.Thread(target=lab.train, args=args, daemon=True).start()
            self.send_json({"ok": True})
        elif self.path == "/stop":
            lab.stop_requested = True
            self.send_json({"ok": True})
        elif self.path == "/reset":
            if lab.running:
                return self.send_json({"error": "stop training first"}, 409)
            with lab.lock:
                lab.reset(data.get("init", "scaled"))
            self.send_json({"ok": True})
        elif self.path == "/predict":
            with lab.lock:
                self.send_json({"outputs": lab.outputs(data["x"])})
        elif self.path == "/teach":
            with lab.lock:
                lab.custom.append((list(data["x"]), int(data["label"])))
            self.send_json({"custom": len(lab.custom)})
        else:
            self.send_json({"error": "not found"}, 404)

    def log_message(self, *args):
        pass  # keep the terminal quiet


if __name__ == "__main__":
    print(f"Digit Lab running. Open http://localhost:{PORT} in your browser.")
    print("Press Ctrl+C here to stop the server.")
    ThreadingHTTPServer(("localhost", PORT), Handler).serve_forever()
