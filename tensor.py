# ------------------ Tensor Class ------------------

class Tensor:
    # ---------- Zero gradients ----------
    def zero_grad(self):
        self.grad = 0.0

    def __init__(self, data, parents=(), op=None, requires_grad=False):
        self.data = data
        self.parents = parents
        self.op = op
        self.requires_grad = requires_grad
        self.grad = 0.0           # gradient storage
        self.backward_fn = None   # will store local backward function

    def __repr__(self):
        return f"Tensor(data={self.data}, op={self.op})"

    # ---------- Addition ----------
    def __add__(self, other):
        out = Tensor(
            data=self.data + other.data,
            parents=(self, other),
            op="add",
            requires_grad=self.requires_grad or other.requires_grad
        )

        def backward_fn():
            if self.requires_grad:
                self.grad += out.grad
            if other.requires_grad:
                other.grad += out.grad

        out.backward_fn = backward_fn
        return out

    # ---------- Multiplication ----------
    def __mul__(self, other):
        out = Tensor(
            data=self.data * other.data,
            parents=(self, other),
            op="mul",
            requires_grad=self.requires_grad or other.requires_grad
        )

        def backward_fn():
            if self.requires_grad:
                self.grad += other.data * out.grad
            if other.requires_grad:
                other.grad += self.data * out.grad

        out.backward_fn = backward_fn
        return out

    # ---------- ReLU ----------
    def relu(self):
        out = Tensor(
            data=self.data if self.data > 0 else 0,
            parents=(self,),
            op="relu",
            requires_grad=self.requires_grad
        )

        def backward_fn():
            if self.requires_grad:
                self.grad += (1.0 if self.data > 0 else 0.0) * out.grad

        out.backward_fn = backward_fn
        return out

    # ---------- Topological sort ----------
    @staticmethod
    def topo_sort(node, visited=None, nodes=None):
        if visited is None:
            visited = set()
        if nodes is None:
            nodes = []

        if node not in visited:
            visited.add(node)
            for parent in node.parents:
                Tensor.topo_sort(parent, visited, nodes)
            nodes.append(node)
        return nodes

    # ---------- Backward ----------
    def backward(self):
        nodes = Tensor.topo_sort(self)
        self.grad = 1.0
        for node in reversed(nodes):
            if node.backward_fn is not None:
                node.backward_fn()


# ------------------ SGD Optimizer ------------------

class SGD:
    def __init__(self, params, lr=0.01):
        self.params = params
        self.lr = lr

    def step(self):
        for p in self.params:
            if p.requires_grad:
                p.data -= self.lr * p.grad

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()


# ------------------ EXISTING TEST CODE (UNCHANGED) ------------------

x = Tensor(2.0, requires_grad=True)
y = Tensor(3.0, requires_grad=True)
z = x + y
z.grad = 1
z.backward()
print(x.grad)

x.zero_grad()
y.zero_grad()
print(x.grad)

x = Tensor(2, requires_grad=True)
y = Tensor(3, requires_grad=True)
z = x + y
z.grad = 1
z.backward()
print("=== Addition Test ===")
print("x.grad =", x.grad)
print("y.grad =", y.grad)

x = Tensor(-2.0, requires_grad=True)
y = Tensor(3.0, requires_grad=True)
b = Tensor(1.0, requires_grad=True)
z = (x * y + b).relu()
print("\n=== ReLU + Multiplication Test ===")
print("z:", z)
print("z.data:", z.data)
print("z.parents:", z.parents)

x = Tensor(5.0, requires_grad=True)
print("\n=== Grad storage check ===")
print("Initial x.grad:", x.grad)

x = Tensor(2.0, requires_grad=True)
y = Tensor(3.0, requires_grad=True)
z = x * y
z.grad = 1
z.backward()
print("\n=== Multiplication Backward Test ===")
print("x.grad =", x.grad)
print("y.grad =", y.grad)

x = Tensor(3.0, requires_grad=True)
z = x * x
z.grad = 1
z.backward()
print("\n=== Gradient Accumulation Test ===")
print("x.grad =", x.grad)
print("\nBackward called successfully")

x = Tensor(2.0, requires_grad=True)
y = Tensor(3.0, requires_grad=True)
z = x * y + y
z.grad = 1
z.backward()
optimizer = SGD(params=[x, y], lr=0.1)
optimizer.step()
optimizer.zero_grad()
print("\n=== SGD Test ===")
print("x.data =", x.data, "y.data =", y.data)
print("x.grad =", x.grad, "y.grad =", y.grad)


# ------------------ STEP 20: TINY MODEL (ADDED) ------------------

print("\n=== Training Tiny Model: y = relu(x * W + b) ===")

# Trainable parameters
W = Tensor(0.1, requires_grad=True)
b = Tensor(0.0, requires_grad=True)

optimizer = SGD(params=[W, b], lr=0.05)

# Dataset: y = 2x
x_values = [0, 1, 2, 3, 4]
y_true_values = [0, 2, 4, 6, 8]

# Training loop
for epoch in range(50):
    total_loss = Tensor(0.0)

    for x_val, y_val in zip(x_values, y_true_values):
        x = Tensor(x_val)
        y_pred = (x * W + b).relu()

        diff = y_pred + Tensor(-y_val)
        loss = diff * diff
        total_loss = total_loss + loss

    total_loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    if epoch % 10 == 0:
        print(f"Epoch {epoch}, Loss = {total_loss.data}")

print("\nTrained W:", W.data)
print("Trained b:", b.data)


# ------------------ XOR NEURAL NETWORK ------------------

print("\n=== Training XOR Network ===")

# XOR dataset
x_values = [[0, 0], [0, 1], [1, 0], [1, 1]]
y_true_values = [0, 1, 1, 0]

# Hidden layer parameters
W1 = Tensor(0.1, requires_grad=True)
W2 = Tensor(0.1, requires_grad=True)
B1 = Tensor(0.0, requires_grad=True)
B2 = Tensor(0.0, requires_grad=True)

# Output layer parameters
W_out1 = Tensor(0.1, requires_grad=True)
W_out2 = Tensor(0.1, requires_grad=True)
B_out = Tensor(0.0, requires_grad=True)

optimizer = SGD(params=[W1, W2, B1, B2, W_out1, W_out2, B_out], lr=0.1)

# Training loop for XOR
for epoch in range(500):
    total_loss = Tensor(0.0)

    for x_val, y_val in zip(x_values, y_true_values):
        # Forward pass
        x0 = Tensor(x_val[0])
        x1 = Tensor(x_val[1])
        H0 = (x0 * W1 + B1).relu()
        H1 = (x1 * W2 + B2).relu()
        y_pred = (H0 * W_out1 + H1 * W_out2 + B_out).relu()

        diff = y_pred + Tensor(-y_val)
        loss = diff * diff
        total_loss = total_loss + loss

    total_loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    if epoch % 50 == 0:
        print(f"Epoch {epoch}, Loss = {total_loss.data}")

# Final predictions
print("\nXOR Predictions after training:")
for x_val in x_values:
    x0 = Tensor(x_val[0])
    x1 = Tensor(x_val[1])
    H0 = (x0 * W1 + B1).relu()
    H1 = (x1 * W2 + B2).relu()
    y_pred = (H0 * W_out1 + H1 * W_out2 + B_out).relu()
    print(f"Input: {x_val}, Predicted: {y_pred.data}")


# ------------------ STEP 21: NUMERICAL GRADIENT CHECK ------------------

def xor_loss_fn():
    total_loss = Tensor(0.0)
    for x_val, y_val in zip(x_values, y_true_values):
        x0 = Tensor(x_val[0])
        x1 = Tensor(x_val[1])
        H0 = (x0 * W1 + B1).relu()
        H1 = (x1 * W2 + B2).relu()
        y_pred = (H0 * W_out1 + H1 * W_out2 + B_out).relu()
        diff = y_pred + Tensor(-y_val)
        loss = diff * diff
        total_loss = total_loss + loss
    return total_loss

def numerical_gradient_check(params, loss_fn, epsilon=1e-5):
    print("\n=== Numerical Gradient Check ===")
    for p in params:
        original_value = p.data

        # f(p + epsilon)
        p.data = original_value + epsilon
        loss_plus = loss_fn()

        # f(p - epsilon)
        p.data = original_value - epsilon
        loss_minus = loss_fn()

        # Numerical gradient
        grad_num = (loss_plus.data - loss_minus.data) / (2 * epsilon)

        # Reset original value
        p.data = original_value

        # Compare with autograd
        print(f"Param: {p}, Autograd grad: {p.grad:.6f}, Numerical grad: {grad_num:.6f}, Difference: {abs(p.grad - grad_num):.6e}")

# Run backward once
total_loss = xor_loss_fn()
total_loss.backward()

# Perform gradient check
numerical_gradient_check([W1, W2, B1, B2, W_out1, W_out2, B_out], xor_loss_fn)


# ------------------ STEP 22: CLEAN ARCHITECTURE (LIGHT REFAC) ------------------

def train_model(x_vals, y_vals, weights, biases, optimizer, epochs=500, print_every=50):
    for epoch in range(epochs):
        total_loss = Tensor(0.0)
        for x_val, y_val in zip(x_vals, y_vals):
            # Forward pass with Tensor conversion
            x0 = Tensor(x_val[0])
            x1 = Tensor(x_val[1])
            H0 = (x0 * weights['W1'] + biases['B1']).relu()
            H1 = (x1 * weights['W2'] + biases['B2']).relu()
            y_pred = (H0 * weights['W_out1'] + H1 * weights['W_out2'] + biases['B_out']).relu()
            diff = y_pred + Tensor(-y_val)
            loss = diff * diff
            total_loss = total_loss + loss

        total_loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if epoch % print_every == 0:
            print(f"Epoch {epoch}, Loss = {total_loss.data}")


# Example usage for XOR network
weights = {'W1': W1, 'W2': W2, 'W_out1': W_out1, 'W_out2': W_out2}
biases = {'B1': B1, 'B2': B2, 'B_out': B_out}

# Reuse train_model without removing previous code
train_model(x_values, y_true_values, weights, biases, optimizer, epochs=500, print_every=100)