# Mini Deep Learning Engine from Scratch

> A custom scalar autograd engine and neural network training system — built entirely in pure Python, without NumPy, PyTorch, or any external ML library.

---

## Description

This project implements automatic differentiation and neural network training from first principles. Every component — from the computational graph and backpropagation algorithm to the SGD optimizer and model architecture — is hand-written in Python.

The XOR problem is used as the primary demonstration: a two-layer network learns XOR exclusively through gradient descent on a hand-built autograd engine.

---

## Features

| Feature | Details |
|---|---|
| **Automatic Differentiation** | Reverse-mode autograd via dynamic computational graphs |
| **Computational Graph** | Implicitly built during each forward pass |
| **Backpropagation** | Topological sort → reverse-order gradient accumulation |
| **SGD Optimizer** | Vanilla stochastic gradient descent with configurable learning rate |
| **Neural Network Training** | Full train loop: forward → backward → step → zero_grad |
| **XOR Problem** | Two-layer scalar network that learns XOR |
| **Numerical Gradient Check** | Finite-difference verification of autograd correctness |

---

## Project Structure

```
deeplearning/
│
├── engine/
│   ├── __init__.py
│   └── tensor.py          # Tensor class + autograd (core)
│
├── optim/
│   ├── __init__.py
│   └── sgd.py             # Stochastic Gradient Descent optimizer
│
├── models/
│   ├── __init__.py
│   └── xor.py             # XORNet — two-layer scalar neural network
│
├── utils/
│   ├── __init__.py
│   └── helpers.py         # Numerical gradient checker
│
├── train.py               # Training entry point
├── requirements.txt
└── README.md
```

---

## How It Works

### 1. Tensor & Computational Graph

Every arithmetic operation (`+`, `*`, `relu`) creates a new `Tensor` and registers a **closure** (`backward_fn`) that knows how to propagate gradients back through that operation.

```python
x = Tensor(2.0, requires_grad=True)
y = Tensor(3.0, requires_grad=True)
z = x * y   # builds graph: z.parents = (x, y)
z.backward()
# x.grad == 3.0,  y.grad == 2.0
```

### 2. Backpropagation

`Tensor.backward()` runs a **depth-first topological sort** of the graph, then iterates in reverse order, calling each node's `backward_fn` to accumulate `∂Loss/∂param` into `param.grad`.

### 3. SGD Update

```
param.data  ←  param.data - learning_rate × param.grad
```

### 4. XOR Network

```
H0 = ReLU( x0 × W1 + B1 )
H1 = ReLU( x1 × W2 + B2 )
y  = ReLU( H0 × W_out1 + H1 × W_out2 + B_out )
```

The network is trained with MSE loss over the four XOR examples.

---

## How to Run

```bash
# Clone / enter the project directory
cd deeplearning

# No external packages required — pure Python 3.10+
# (Optional dev tools listed in requirements.txt)
pip install -r requirements.txt

# Train the XOR network
python train.py
```

---

## Example Output

```
Training XOR network ...

  Epoch     0  |  Loss = 0.040000
  Epoch   100  |  Loss = 0.040000
  Epoch   200  |  Loss = 0.039918
  Epoch   300  |  Loss = 0.021376
  Epoch   400  |  Loss = 0.003418
  Epoch   500  |  Loss = 0.001423
  Epoch   600  |  Loss = 0.000812
  Epoch   700  |  Loss = 0.000553
  Epoch   800  |  Loss = 0.000414
  Epoch   900  |  Loss = 0.000327
  Epoch   999  |  Loss = 0.000267

Training complete.

--- XOR Predictions ---
  Input          Target    Predicted   Rounded
  ----------------------------------------------
  [0, 0]              0    0.000000          0
  [0, 1]              1    0.983241          1
  [1, 0]              1    0.983241          1
  [1, 1]              0    0.016364          0

=== Numerical Gradient Check ===
Param        Autograd    Numerical       |Diff|
------------------------------------------------
param[0]     0.000000     0.000000     0.00e+00
param[1]     0.000000     0.000000     0.00e+00
...
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| ML Libraries | **None** — built from scratch |
| External deps | None (pure stdlib) |

---

## Key Concepts Demonstrated

- **Reverse-mode automatic differentiation** (like PyTorch / JAX under the hood)
- **Dynamic computational graph** construction during forward pass
- **Topological sort** for correct gradient propagation order
- **Gradient accumulation** to handle shared nodes (e.g. `z = x * x`)
- **Numerical gradient checking** as a debugging / verification tool

---

## Author

Built as a deep-learning systems project to understand autograd from the ground up.
