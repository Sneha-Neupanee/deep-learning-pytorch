"""
utils/helpers.py
~~~~~~~~~~~~~~~~
General-purpose utilities for the mini deep-learning engine.

Currently provides a numerical gradient checker that lets you verify
backpropagation correctness by comparing autograd gradients against
finite-difference estimates.
"""

from engine.tensor import Tensor


def numerical_gradient_check(
    params: list[Tensor],
    loss_fn,
    epsilon: float = 1e-5,
    verbose: bool = True,
) -> dict:
    """
    Verify autograd gradients against finite-difference estimates.

    For each parameter p the function computes:

        grad_numerical  =  ( L(p + ε) - L(p - ε) ) / (2ε)

    and compares it with the gradient already stored in p.grad.

    Parameters
    ----------
    params : list[Tensor]
        Parameters whose gradients will be checked.  Each parameter
        must already have p.grad set (i.e. backward() was called on
        the loss before this function is invoked).
    loss_fn : callable
        Zero-argument callable that returns a Tensor representing the
        total scalar loss.  It must rebuild the full forward graph each
        time it is called.
    epsilon : float
        Perturbation used for finite differences (default 1e-5).
    verbose : bool
        If True, print a formatted comparison for each parameter.

    Returns
    -------
    dict
        Mapping  param_id → {"autograd": float, "numerical": float,
        "diff": float}  for programmatic inspection.
    """
    results = {}

    if verbose:
        print("\n=== Numerical Gradient Check ===")
        header = f"{'Param':<12} {'Autograd':>12} {'Numerical':>12} {'|Diff|':>12}"
        print(header)
        print("-" * len(header))

    for i, p in enumerate(params):
        original = p.data

        # Forward pass at (p + ε)
        p.data = original + epsilon
        loss_plus = loss_fn()

        # Forward pass at (p - ε)
        p.data = original - epsilon
        loss_minus = loss_fn()

        # Central finite-difference estimate
        grad_numerical = (loss_plus.data - loss_minus.data) / (2 * epsilon)

        # Restore original value
        p.data = original

        diff = abs(p.grad - grad_numerical)
        results[i] = {
            "autograd": p.grad,
            "numerical": grad_numerical,
            "diff": diff,
        }

        if verbose:
            print(
                f"param[{i}]    "
                f"{p.grad:>12.6f} "
                f"{grad_numerical:>12.6f} "
                f"{diff:>12.2e}"
            )

    return results
