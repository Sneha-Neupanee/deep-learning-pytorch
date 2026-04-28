"""
engine/tensor.py
~~~~~~~~~~~~~~~~
Core Tensor class with scalar automatic differentiation.

Each Tensor wraps a single scalar value and tracks the computational
graph needed to compute gradients via backpropagation.  The graph is
built implicitly as operations are performed; calling .backward() on
the output node walks the graph in reverse-topological order and
accumulates gradients into each leaf parameter.
"""


class Tensor:
    """
    A scalar value container that supports automatic differentiation.

    Parameters
    ----------
    data : float
        The numerical value of this tensor.
    parents : tuple[Tensor, ...]
        The upstream tensors that produced this tensor (used to build
        the computational graph).
    op : str | None
        Label describing the operation that created this tensor (used
        for debugging / repr).
    requires_grad : bool
        Whether gradients should flow through this tensor.
    """

    def __init__(self, data, parents=(), op=None, requires_grad=False):
        self.data = float(data)
        self.parents = parents          # parent nodes in the graph
        self.op = op                    # operation label
        self.requires_grad = requires_grad
        self.grad = 0.0                 # accumulated gradient (∂L/∂self)
        self.backward_fn = None         # local backward closure

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def __repr__(self):
        return f"Tensor(data={self.data:.4f}, op={self.op})"

    # ------------------------------------------------------------------
    # Forward operations  (each returns a new Tensor and registers a
    # closure that knows how to propagate the gradient backward)
    # ------------------------------------------------------------------

    def __add__(self, other):
        """
        z = self + other
        ∂z/∂self  = 1  →  self.grad  += 1 * out.grad
        ∂z/∂other = 1  →  other.grad += 1 * out.grad
        """
        out = Tensor(
            data=self.data + other.data,
            parents=(self, other),
            op="add",
            requires_grad=self.requires_grad or other.requires_grad,
        )

        def backward_fn():
            if self.requires_grad:
                self.grad += out.grad
            if other.requires_grad:
                other.grad += out.grad

        out.backward_fn = backward_fn
        return out

    def __mul__(self, other):
        """
        z = self * other
        ∂z/∂self  = other.data  →  self.grad  += other.data * out.grad
        ∂z/∂other = self.data   →  other.grad += self.data  * out.grad
        """
        out = Tensor(
            data=self.data * other.data,
            parents=(self, other),
            op="mul",
            requires_grad=self.requires_grad or other.requires_grad,
        )

        def backward_fn():
            if self.requires_grad:
                self.grad += other.data * out.grad
            if other.requires_grad:
                other.grad += self.data * out.grad

        out.backward_fn = backward_fn
        return out

    def __neg__(self):
        """Unary negation: z = -self."""
        out = Tensor(
            data=-self.data,
            parents=(self,),
            op="neg",
            requires_grad=self.requires_grad,
        )

        def backward_fn():
            if self.requires_grad:
                self.grad += -out.grad

        out.backward_fn = backward_fn
        return out

    def __sub__(self, other):
        """z = self - other  (convenience wrapper around add + neg)."""
        return self + (-other)

    def relu(self):
        """
        z = max(0, self)
        ∂z/∂self = 1 if self.data > 0 else 0  (sub-gradient at 0 → 0)
        """
        out = Tensor(
            data=self.data if self.data > 0 else 0.0,
            parents=(self,),
            op="relu",
            requires_grad=self.requires_grad,
        )

        def backward_fn():
            if self.requires_grad:
                self.grad += (1.0 if self.data > 0 else 0.0) * out.grad

        out.backward_fn = backward_fn
        return out

    def sigmoid(self):
        """
        z = 1 / (1 + exp(-self))
        ∂z/∂self = z * (1 - z)

        Used as the output activation for binary classification tasks.
        Squashes output to (0, 1) so it can be interpreted as a
        probability and never suffers from the dead-neuron problem.
        """
        import math
        sig = 1.0 / (1.0 + math.exp(-self.data))
        out = Tensor(
            data=sig,
            parents=(self,),
            op="sigmoid",
            requires_grad=self.requires_grad,
        )

        def backward_fn():
            if self.requires_grad:
                # ∂sigmoid/∂x = sigmoid(x) * (1 - sigmoid(x))
                self.grad += sig * (1.0 - sig) * out.grad

        out.backward_fn = backward_fn
        return out

    # ------------------------------------------------------------------
    # Backpropagation
    # ------------------------------------------------------------------

    @staticmethod
    def _topo_sort(node, visited=None, order=None):
        """
        Depth-first traversal that produces a list of nodes in
        topological order (parents before children).
        """
        if visited is None:
            visited = set()
        if order is None:
            order = []

        if node not in visited:
            visited.add(node)
            for parent in node.parents:
                Tensor._topo_sort(parent, visited, order)
            order.append(node)

        return order

    def backward(self):
        """
        Compute gradients for every node in the computational graph via
        reverse-mode automatic differentiation.

        Sets self.grad = 1.0 (the loss node's own gradient w.r.t. itself)
        and then walks the graph in reverse-topological order, calling
        each node's backward_fn to accumulate gradients into parents.
        """
        nodes = Tensor._topo_sort(self)
        self.grad = 1.0                        # ∂L/∂L = 1

        for node in reversed(nodes):
            if node.backward_fn is not None:
                node.backward_fn()

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def zero_grad(self):
        """Reset the accumulated gradient to zero."""
        self.grad = 0.0
