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
    y_pred = ReLU( H0 * W_out1 + H1 * W_out2 + B_out )

All weights are scalar Tensors; this keeps the implementation simple
and directly tied to the custom autograd engine.
"""

from engine.tensor import Tensor


class XORNet:
    """
    Scalar two-layer neural network for solving the XOR problem.

    The model deliberately uses scalar weights (one weight per neuron
    connection) rather than matrices, so the forward pass stays fully
    compatible with the Tensor scalar autograd engine.

    Parameters
    ----------
    w_init : float
        Initial value for all weight parameters (default 0.1).
    b_init : float
        Initial value for all bias parameters (default 0.0).
    """

    def __init__(self, w_init: float = 0.1, b_init: float = 0.0):
        # Hidden layer weights and biases
        self.W1 = Tensor(w_init, requires_grad=True)   # weight for input x0 → H0
        self.W2 = Tensor(w_init, requires_grad=True)   # weight for input x1 → H1
        self.B1 = Tensor(b_init, requires_grad=True)   # bias for H0
        self.B2 = Tensor(b_init, requires_grad=True)   # bias for H1

        # Output layer weights and bias
        self.W_out1 = Tensor(w_init, requires_grad=True)  # H0 → output
        self.W_out2 = Tensor(w_init, requires_grad=True)  # H1 → output
        self.B_out  = Tensor(b_init, requires_grad=True)  # output bias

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

        # Output neuron (ReLU activation)
        y_pred = (H0 * self.W_out1 + H1 * self.W_out2 + self.B_out).relu()

        return y_pred

    def __call__(self, x0_val: float, x1_val: float) -> Tensor:
        return self.forward(x0_val, x1_val)
