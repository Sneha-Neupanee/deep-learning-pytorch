"""
optim/sgd.py
~~~~~~~~~~~~
Stochastic Gradient Descent (SGD) optimizer.

Applies the vanilla gradient-descent update rule to every parameter
that has requires_grad=True after backpropagation has been run.
"""

from engine.tensor import Tensor


class SGD:
    """
    Vanilla Stochastic Gradient Descent optimizer.

    Parameters
    ----------
    params : list[Tensor]
        Learnable parameters to optimize.
    lr : float
        Learning rate (step size), default 0.01.

    Usage
    -----
    optimizer = SGD(model.parameters(), lr=0.1)

    for epoch in range(epochs):
        loss = forward_pass(...)
        loss.backward()
        optimizer.step()       # update weights
        optimizer.zero_grad()  # clear gradients for next iteration
    """

    def __init__(self, params: list[Tensor], lr: float = 0.01):
        self.params = params
        self.lr = lr

    def step(self):
        """
        Apply one gradient-descent step to all tracked parameters.

        Update rule:  param.data  ←  param.data - lr * param.grad
        """
        for p in self.params:
            if p.requires_grad:
                p.data -= self.lr * p.grad

    def zero_grad(self):
        """
        Reset gradients of all tracked parameters to zero.

        Must be called after every optimizer.step() to prevent gradient
        accumulation across iterations.
        """
        for p in self.params:
            p.zero_grad()
