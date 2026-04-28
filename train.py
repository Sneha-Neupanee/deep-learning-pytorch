"""
train.py
~~~~~~~~
Entry point for training the XOR neural network.

Runs the full training pipeline:
  1. Initialise the XORNet model and SGD optimizer.
  2. Run forward + backward passes for a fixed number of epochs.
  3. Print loss every `print_every` epochs.
  4. Display final predictions against ground truth.
  5. (Optional) Run a numerical gradient check to verify autograd.

Usage
-----
    python train.py
"""

from engine.tensor import Tensor
from models.xor import XORNet
from optim.sgd import SGD
from utils.helpers import numerical_gradient_check


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

XOR_INPUTS  = [[0, 0], [0, 1], [1, 0], [1, 1]]
XOR_TARGETS = [0,      1,      1,      0]


# ---------------------------------------------------------------------------
# Loss function
# ---------------------------------------------------------------------------

def mse_loss(model: XORNet, x_vals: list, y_vals: list) -> Tensor:
    """
    Mean-squared-error loss over the entire dataset.

    Builds a fresh computational graph every call so that backward()
    can be invoked cleanly on the returned Tensor.

    Parameters
    ----------
    model   : XORNet instance.
    x_vals  : List of [x0, x1] input pairs.
    y_vals  : List of target scalar values.

    Returns
    -------
    Tensor  : Scalar total MSE loss.
    """
    total_loss = Tensor(0.0)
    for (x0, x1), y_target in zip(x_vals, y_vals):
        y_pred = model(x0, x1)
        diff   = y_pred + Tensor(-y_target)   # y_pred - y_target
        loss   = diff * diff                  # squared error
        total_loss = total_loss + loss
    return total_loss


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    model: XORNet,
    optimizer: SGD,
    x_vals: list,
    y_vals: list,
    epochs: int = 1000,
    print_every: int = 100,
) -> None:
    """
    Run the gradient-descent training loop.

    Each iteration:
      1. Forward pass  → compute MSE loss.
      2. Backward pass → accumulate gradients.
      3. Optimizer step → update parameters.
      4. Zero gradients → prepare for next iteration.

    Parameters
    ----------
    model       : XORNet to train.
    optimizer   : SGD optimizer wrapping model.parameters().
    x_vals      : Input pairs.
    y_vals      : Target values.
    epochs      : Total number of training epochs.
    print_every : Log loss every this many epochs.
    """
    print("Training XOR network ...\n")
    for epoch in range(epochs):
        loss = mse_loss(model, x_vals, y_vals)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if epoch % print_every == 0 or epoch == epochs - 1:
            print(f"  Epoch {epoch:>5d}  |  Loss = {loss.data:.6f}")

    print("\nTraining complete.")


# ---------------------------------------------------------------------------
# Inference helper
# ---------------------------------------------------------------------------

def print_predictions(model: XORNet, x_vals: list, y_vals: list) -> None:
    """
    Run inference and display predictions alongside ground truth.
    """
    print("\n--- XOR Predictions ---")
    print(f"  {'Input':<12} {'Target':>8} {'Predicted':>12} {'Rounded':>9}")
    print("  " + "-" * 46)
    for (x0, x1), y_target in zip(x_vals, y_vals):
        y_pred = model(x0, x1)
        print(
            f"  [{x0}, {x1}]       "
            f"{y_target:>8}  "
            f"{y_pred.data:>12.6f}  "
            f"{round(y_pred.data):>8}"
        )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main():
    # ── Hyper-parameters ──────────────────────────────────────────────────
    LEARNING_RATE = 0.1
    EPOCHS        = 1000
    PRINT_EVERY   = 100

    # ── Model & optimizer ─────────────────────────────────────────────────
    model     = XORNet(scale=0.5, seed=42)   # random init breaks weight symmetry
    optimizer = SGD(model.parameters(), lr=LEARNING_RATE)

    # ── Train ─────────────────────────────────────────────────────────────
    train(
        model,
        optimizer,
        XOR_INPUTS,
        XOR_TARGETS,
        epochs=EPOCHS,
        print_every=PRINT_EVERY,
    )

    # ── Evaluate ──────────────────────────────────────────────────────────
    print_predictions(model, XOR_INPUTS, XOR_TARGETS)

    # ── Numerical gradient check (sanity check autograd) ──────────────────
    print("\nRunning numerical gradient check on trained model ...")

    # Recompute gradients on the final checkpoint before the check
    final_loss = mse_loss(model, XOR_INPUTS, XOR_TARGETS)
    final_loss.backward()

    def loss_fn():
        return mse_loss(model, XOR_INPUTS, XOR_TARGETS)

    numerical_gradient_check(model.parameters(), loss_fn)


if __name__ == "__main__":
    main()
