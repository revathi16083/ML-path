"""
PyTorch Fundamentals
====================
Learn the basics of PyTorch: tensors, autograd, and building blocks.
"""

import torch
import torch.nn as nn
import numpy as np

print("=" * 60)
print("PYTORCH FUNDAMENTALS")
print("=" * 60)

# Check PyTorch version and CUDA availability
print(f"\nPyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")

# ============================================================================
# 1. TENSORS (PyTorch's NumPy)
# ============================================================================
print("\n\n1. Tensors - The Foundation")
print("-" * 40)
print("""
Tensors are like NumPy arrays but:
- Can run on GPU for speed
- Support automatic differentiation
- Designed for deep learning
""")

# Create tensors
a = torch.tensor([1, 2, 3, 4, 5])
b = torch.tensor([[1, 2], [3, 4], [5, 6]])
c = torch.zeros(3, 3)
d = torch.ones(2, 4)
e = torch.rand(2, 3)  # Random values 0-1

print(f"1D Tensor: {a}")
print(f"Shape: {a.shape}")
print(f"\n2D Tensor:\n{b}")
print(f"Shape: {b.shape}")
print(f"\nZeros:\n{c}")
print(f"\nRandom:\n{e}")

# Tensor operations (similar to NumPy)
x = torch.tensor([1.0, 2.0, 3.0])
y = torch.tensor([4.0, 5.0, 6.0])

print(f"\nx = {x}")
print(f"y = {y}")
print(f"x + y = {x + y}")
print(f"x * y = {x * y}")
print(f"x @ y (dot product) = {x @ y}")

# ============================================================================
# 2. NUMPY CONVERSION
# ============================================================================
print("\n\n2. NumPy ↔ PyTorch Conversion")
print("-" * 40)

# NumPy to PyTorch
np_array = np.array([1, 2, 3, 4])
torch_tensor = torch.from_numpy(np_array)
print(f"NumPy array: {np_array}")
print(f"PyTorch tensor: {torch_tensor}")

# PyTorch to NumPy
tensor = torch.tensor([5, 6, 7, 8])
numpy_array = tensor.numpy()
print(f"\nPyTorch tensor: {tensor}")
print(f"NumPy array: {numpy_array}")

# ============================================================================
# 3. AUTOGRAD - AUTOMATIC DIFFERENTIATION
# ============================================================================
print("\n\n3. Autograd - The Magic of PyTorch")
print("-" * 40)
print("""
Autograd automatically computes gradients for backpropagation.
You don't need to manually calculate derivatives!

Key: Set requires_grad=True to track operations
""")

# Simple example: f(x) = x²
x = torch.tensor(3.0, requires_grad=True)
print(f"x = {x}")

# Forward pass
y = x ** 2
print(f"y = x² = {y}")

# Backward pass (compute gradient)
y.backward()
print(f"dy/dx = 2x = {x.grad}")  # Should be 2*3 = 6

# More complex example: f(x, y) = x²y + y³
print("\n\nMore complex: f(x, y) = x²y + y³")
x = torch.tensor(2.0, requires_grad=True)
y = torch.tensor(3.0, requires_grad=True)

z = x**2 * y + y**3
print(f"x = {x.item()}, y = {y.item()}")
print(f"z = x²y + y³ = {z.item()}")

# Compute gradients
z.backward()
print(f"∂z/∂x = 2xy = {x.grad}")  # 2*2*3 = 12
print(f"∂z/∂y = x² + 3y² = {y.grad}")  # 4 + 27 = 31

# ============================================================================
# 4. NEURAL NETWORK BUILDING BLOCKS
# ============================================================================
print("\n\n4. Neural Network Layers")
print("-" * 40)

# Linear layer (fully connected)
input_size = 5
output_size = 3
linear = nn.Linear(input_size, output_size)

print(f"Linear layer: {input_size} → {output_size}")
print(f"Weights shape: {linear.weight.shape}")
print(f"Bias shape: {linear.bias.shape}")

# Test with sample input
x = torch.randn(2, 5)  # Batch of 2 samples, 5 features each
output = linear(x)
print(f"\nInput shape: {x.shape}")
print(f"Output shape: {output.shape}")

# Activation functions
print("\n\nActivation Functions:")
x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
print(f"Input: {x}")
print(f"ReLU: {torch.relu(x)}")
print(f"Sigmoid: {torch.sigmoid(x)}")
print(f"Tanh: {torch.tanh(x)}")

# ============================================================================
# 5. BUILDING A SIMPLE MODEL
# ============================================================================
print("\n\n5. Building a Neural Network Model")
print("-" * 40)

class SimpleNet(nn.Module):
    """
    A simple 3-layer neural network
    """
    def __init__(self, input_size, hidden_size, output_size):
        super(SimpleNet, self).__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.layer2 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        """Forward pass"""
        x = torch.relu(self.layer1(x))  # Hidden layer with ReLU
        x = torch.sigmoid(self.layer2(x))  # Output layer with Sigmoid
        return x

# Create model
model = SimpleNet(input_size=10, hidden_size=20, output_size=2)
print(model)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
print(f"\nTotal parameters: {total_params}")

# Test forward pass
x = torch.randn(5, 10)  # Batch of 5 samples
output = model(x)
print(f"\nInput shape: {x.shape}")
print(f"Output shape: {output.shape}")
print(f"Sample output:\n{output[:2]}")

# ============================================================================
# 6. LOSS FUNCTIONS
# ============================================================================
print("\n\n6. Loss Functions")
print("-" * 40)

# Mean Squared Error (for regression)
predictions = torch.tensor([2.5, 3.0, 4.5])
targets = torch.tensor([2.0, 3.5, 4.0])
mse_loss = nn.MSELoss()
loss = mse_loss(predictions, targets)
print(f"MSE Loss: {loss.item():.4f}")

# Cross Entropy Loss (for classification)
# Predictions: raw scores (logits) for 3 classes
logits = torch.tensor([[2.0, 1.0, 0.1],
                       [0.5, 2.0, 1.0]])
# Targets: class indices
targets = torch.tensor([0, 1])  # First sample is class 0, second is class 1

ce_loss = nn.CrossEntropyLoss()
loss = ce_loss(logits, targets)
print(f"\nCross Entropy Loss: {loss.item():.4f}")

# ============================================================================
# 7. OPTIMIZERS
# ============================================================================
print("\n\n7. Optimizers")
print("-" * 40)
print("""
Optimizers update model weights based on gradients.
Common optimizers:
- SGD: Stochastic Gradient Descent (basic)
- Adam: Adaptive learning rate (popular, works well)
- RMSprop: Good for RNNs
""")

# Create a simple model and optimizer
model = SimpleNet(10, 20, 2)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

print(f"Optimizer: {optimizer.__class__.__name__}")
print(f"Learning rate: 0.001")

# Simulate one training step
x = torch.randn(32, 10)  # Batch of 32
y = torch.randint(0, 2, (32,))  # Random labels

# Forward pass
outputs = model(x)

# Calculate loss (convert to probabilities for binary classification)
loss_fn = nn.CrossEntropyLoss()
loss = loss_fn(outputs, y)

print(f"\nBefore optimization - Loss: {loss.item():.4f}")

# Backward pass
optimizer.zero_grad()  # Clear old gradients
loss.backward()         # Compute gradients

# Check gradient
first_param = next(model.parameters())
print(f"Gradient norm: {first_param.grad.norm().item():.4f}")

# Update weights
optimizer.step()

print("Optimizer step completed!")

# ============================================================================
# 8. GPU ACCELERATION
# ============================================================================
print("\n\n8. GPU Acceleration")
print("-" * 40)

if torch.cuda.is_available():
    # Move model to GPU
    device = torch.device("cuda")
    model = model.to(device)

    # Move data to GPU
    x_gpu = torch.randn(32, 10).to(device)

    # Forward pass on GPU
    output_gpu = model(x_gpu)

    print(f"Model on: {next(model.parameters()).device}")
    print(f"Data on: {x_gpu.device}")
    print(f"Output on: {output_gpu.device}")
    print("\n✓ Successfully ran on GPU!")
else:
    print("CUDA not available. Running on CPU.")
    print("For GPU acceleration, install PyTorch with CUDA support.")

# ============================================================================
# 9. SAVING AND LOADING MODELS
# ============================================================================
print("\n\n9. Saving and Loading Models")
print("-" * 40)

# Save model
model_cpu = SimpleNet(10, 20, 2)
torch.save(model_cpu.state_dict(), '06_deep_learning_pytorch/simple_model.pth')
print("Model saved to: simple_model.pth")

# Load model
new_model = SimpleNet(10, 20, 2)
new_model.load_state_dict(torch.load('06_deep_learning_pytorch/simple_model.pth'))
print("Model loaded successfully!")

# Verify they're the same
x_test = torch.randn(1, 10)
out1 = model_cpu(x_test)
out2 = new_model(x_test)
print(f"Outputs match: {torch.allclose(out1, out2)}")

# ============================================================================
# KEY TAKEAWAYS
# ============================================================================
print("\n\n" + "=" * 60)
print("KEY TAKEAWAYS")
print("=" * 60)
print("""
PYTORCH FUNDAMENTALS:

1. Tensors:
   - Like NumPy arrays but GPU-accelerated
   - torch.tensor(), torch.zeros(), torch.rand()
   - Easy conversion with NumPy

2. Autograd:
   - Automatic differentiation
   - Set requires_grad=True
   - Call .backward() to compute gradients
   - NO MANUAL CALCULUS NEEDED!

3. Neural Network Modules (nn.Module):
   - Define layers in __init__
   - Implement forward pass in forward()
   - PyTorch handles backward pass automatically

4. Common Layers:
   - nn.Linear: Fully connected layer
   - nn.Conv2d: Convolutional layer (for images)
   - nn.ReLU, nn.Sigmoid: Activation functions

5. Loss Functions:
   - nn.MSELoss: Regression
   - nn.CrossEntropyLoss: Classification
   - Automatically differentiable

6. Optimizers:
   - torch.optim.SGD: Basic optimizer
   - torch.optim.Adam: Popular, adaptive learning
   - optimizer.zero_grad() → loss.backward() → optimizer.step()

7. GPU Acceleration:
   - .to(device) moves model/data to GPU
   - Massive speedup for large models
   - Same code works on CPU/GPU

8. Model Persistence:
   - torch.save() and torch.load()
   - Save state_dict() for weights only
   - Save entire model if needed

TYPICAL TRAINING LOOP:
```python
for epoch in range(num_epochs):
    for batch_x, batch_y in dataloader:
        # Forward pass
        outputs = model(batch_x)
        loss = loss_fn(outputs, batch_y)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

WHY PYTORCH?
✓ Intuitive and Pythonic
✓ Dynamic computation graphs
✓ Excellent debugging
✓ Strong research community
✓ Production-ready (PyTorch 2.0+)

NEXT: Move to simple_classifier.py to build your first complete model!
""")
