"""
models/xor.py
~~~~~~~~~~~~~
A minimal two-layer neural network that learns the XOR function.

Architecture
------------
Input (x0, x1)
    │
    ├─ H0 = ReLU( x0 * W1 + B1 )   ← hidden neuron 1
    └─ H1 = ReLU( x1 * W2 + B2 )   ← hidden neuron 2
                │
    y_pred = sigmoid( H0 * W_out1 + H1 * W_out2 + B_out )

All weights are scalar Tensors; this keeps the implementation simple
and directly tied to the custom autograd engine.

Note on initialisation
----------------------
Weights are drawn from Uniform(-scale, +scale) by default.  Using
identical initial weights (e.g. all 0.1) causes symmetry breaking
failure: every neuron receives the same gradient and the network
cannot learn XOR.  Random initialisation breaks this symmetry.
"""

import random
from engine.tensor import Tensor


class XORNet:
    """
    Scalar two-layer neural network for solving the XOR problem.

    The model deliberately uses scalar weights (one weight per neuron
    connection) rather than matrices, so the forward pass stays fully
    compatible with the Tensor scalar autograd engine.

    Parameters
    ----------
    scale : float
        Weights are drawn from Uniform(-scale, +scale).  Distinct
        random values break the symmetry that prevents the network
        from learning XOR when all weights start equal.
    seed : int | None
        Optional random seed for reproducibility.
    """

    def __init__(self, scale: float = 0.5, seed: int | None = 42):
        if seed is not None:
            random.seed(seed)

        def _w() -> Tensor:
            """Sample a weight uniformly from [-scale, +scale]."""
            return Tensor(random.uniform(-scale, scale), requires_grad=True)

        # Hidden layer weights and biases
        self.W1 = _w()                              # weight for input x0 → H0
        self.W2 = _w()                              # weight for input x1 → H1
        self.B1 = Tensor(0.0, requires_grad=True)   # bias for H0
        self.B2 = Tensor(0.0, requires_grad=True)   # bias for H1

        # Output layer weights and bias
        self.W_out1 = _w()                          # H0 → output
        self.W_out2 = _w()                          # H1 → output
        self.B_out  = Tensor(0.0, requires_grad=True)  # output bias

    def parameters(self) -> list:
        """Return all learnable parameters as a flat list."""
        return [
            self.W1, self.W2,
            self.B1, self.B2,
            self.W_out1, self.W_out2,
            self.B_out,
        ]

    def forward(self, x0_val: float, x1_val: float) -> Tensor:
        """
        Run one forward pass for a single XOR input pair.

        Parameters
        ----------
        x0_val : float
            First input bit (0 or 1).
        x1_val : float
            Second input bit (0 or 1).

        Returns
        -------
        Tensor
            Scalar prediction (ideally 0 or 1 after training).
        """
        x0 = Tensor(x0_val)
        x1 = Tensor(x1_val)

        # Hidden neurons (ReLU activations)
        H0 = (x0 * self.W1 + self.B1).relu()
        H1 = (x1 * self.W2 + self.B2).relu()

        # Output neuron — sigmoid squashes output to (0, 1)
        # and avoids the dead-ReLU problem on the output layer.
        y_pred = (H0 * self.W_out1 + H1 * self.W_out2 + self.B_out).sigmoid()

        return y_pred

    def __call__(self, x0_val: float, x1_val: float) -> Tensor:
        return self.forward(x0_val, x1_val)
