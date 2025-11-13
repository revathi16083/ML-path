"""
Building a Neural Network from Scratch
=======================================
Understanding how neural networks work by implementing one without frameworks.
This is educational - in practice, you'd use PyTorch or TensorFlow!
"""

import numpy as np
import matplotlib.pyplot as plt

print("=" * 60)
print("NEURAL NETWORK FROM SCRATCH")
print("=" * 60)

# ============================================================================
# 1. ACTIVATION FUNCTIONS
# ============================================================================
print("\n1. Activation Functions")
print("-" * 40)
print("""
Activation functions add non-linearity, allowing networks to learn complex patterns.

Common functions:
- Sigmoid: σ(x) = 1 / (1 + e^(-x))  → outputs between 0 and 1
- ReLU: max(0, x)  → outputs x if positive, else 0
- Tanh: (e^x - e^(-x)) / (e^x + e^(-x))  → outputs between -1 and 1
""")

def sigmoid(x):
    """Sigmoid activation function"""
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))  # Clip to prevent overflow

def sigmoid_derivative(x):
    """Derivative of sigmoid for backpropagation"""
    return x * (1 - x)

def relu(x):
    """ReLU activation function"""
    return np.maximum(0, x)

def relu_derivative(x):
    """Derivative of ReLU"""
    return (x > 0).astype(float)

# Visualize activation functions
x = np.linspace(-5, 5, 100)
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(x, sigmoid(x), label='Sigmoid', linewidth=2)
plt.plot(x, relu(x), label='ReLU', linewidth=2)
plt.plot(x, np.tanh(x), label='Tanh', linewidth=2)
plt.xlabel('Input')
plt.ylabel('Output')
plt.title('Activation Functions')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(x, sigmoid_derivative(sigmoid(x)), label='Sigmoid Derivative', linewidth=2)
plt.plot(x, relu_derivative(x), label='ReLU Derivative', linewidth=2)
plt.xlabel('Input')
plt.ylabel('Derivative')
plt.title('Derivatives (for Backpropagation)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('05_neural_networks_scratch/plot1_activations.png', dpi=100, bbox_inches='tight')
plt.close()
print("Saved: plot1_activations.png")

# ============================================================================
# 2. NEURAL NETWORK CLASS
# ============================================================================
print("\n2. Building the Neural Network Class")
print("-" * 40)

class NeuralNetwork:
    """
    A simple 3-layer neural network (input → hidden → output)
    """

    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.1):
        """
        Initialize network with random weights

        Args:
            input_size: Number of input features
            hidden_size: Number of neurons in hidden layer
            output_size: Number of output neurons
            learning_rate: How fast the network learns
        """
        self.learning_rate = learning_rate

        # Initialize weights randomly (small values)
        # Shape: (input_size, hidden_size)
        self.weights_input_hidden = np.random.randn(input_size, hidden_size) * 0.5

        # Shape: (hidden_size, output_size)
        self.weights_hidden_output = np.random.randn(hidden_size, output_size) * 0.5

        # Initialize biases
        self.bias_hidden = np.zeros((1, hidden_size))
        self.bias_output = np.zeros((1, output_size))

        print(f"Initialized network: {input_size} → {hidden_size} → {output_size}")
        print(f"Learning rate: {learning_rate}")

    def forward(self, X):
        """
        Forward pass: compute predictions

        Args:
            X: Input data (samples, features)

        Returns:
            output: Predictions
        """
        # Hidden layer
        self.hidden_input = np.dot(X, self.weights_input_hidden) + self.bias_hidden
        self.hidden_output = sigmoid(self.hidden_input)

        # Output layer
        self.output_input = np.dot(self.hidden_output, self.weights_hidden_output) + self.bias_output
        self.output = sigmoid(self.output_input)

        return self.output

    def backward(self, X, y, output):
        """
        Backward pass: update weights using gradient descent

        Args:
            X: Input data
            y: True labels
            output: Predicted output
        """
        # Calculate error
        output_error = y - output

        # Output layer gradients
        output_delta = output_error * sigmoid_derivative(output)

        # Hidden layer error (how much did hidden layer contribute to output error?)
        hidden_error = output_delta.dot(self.weights_hidden_output.T)
        hidden_delta = hidden_error * sigmoid_derivative(self.hidden_output)

        # Update weights and biases
        self.weights_hidden_output += self.hidden_output.T.dot(output_delta) * self.learning_rate
        self.bias_output += np.sum(output_delta, axis=0, keepdims=True) * self.learning_rate

        self.weights_input_hidden += X.T.dot(hidden_delta) * self.learning_rate
        self.bias_hidden += np.sum(hidden_delta, axis=0, keepdims=True) * self.learning_rate

    def train(self, X, y, epochs=1000, verbose=True):
        """
        Train the network

        Args:
            X: Training data
            y: Training labels
            epochs: Number of training iterations
            verbose: Print progress
        """
        losses = []

        for epoch in range(epochs):
            # Forward pass
            output = self.forward(X)

            # Backward pass
            self.backward(X, y, output)

            # Calculate loss (Mean Squared Error)
            loss = np.mean((y - output) ** 2)
            losses.append(loss)

            # Print progress
            if verbose and (epoch % 100 == 0 or epoch == epochs - 1):
                accuracy = np.mean((output > 0.5) == y) * 100
                print(f"Epoch {epoch:4d} | Loss: {loss:.6f} | Accuracy: {accuracy:.2f}%")

        return losses

    def predict(self, X):
        """Make predictions"""
        output = self.forward(X)
        return (output > 0.5).astype(int)


# ============================================================================
# 3. SIMPLE EXAMPLE: XOR PROBLEM
# ============================================================================
print("\n\n3. Training on XOR Problem")
print("-" * 40)
print("""
XOR (Exclusive OR) is a classic problem that linear models can't solve.
It requires a neural network!

Truth table:
  Input 1 | Input 2 | Output
  --------|---------|-------
     0    |    0    |   0
     0    |    1    |   1
     1    |    0    |   1
     1    |    1    |   0
""")

# Create XOR dataset
X_xor = np.array([[0, 0],
                  [0, 1],
                  [1, 0],
                  [1, 1]])

y_xor = np.array([[0],
                  [1],
                  [1],
                  [0]])

print("Training data:")
for i in range(len(X_xor)):
    print(f"  Input: {X_xor[i]} → Output: {y_xor[i][0]}")

# Create and train network
print("\nCreating neural network...")
nn = NeuralNetwork(input_size=2, hidden_size=4, output_size=1, learning_rate=0.5)

print("\nTraining...")
losses = nn.train(X_xor, y_xor, epochs=1000, verbose=True)

# Test predictions
print("\n\nFinal Predictions:")
predictions = nn.predict(X_xor)
for i in range(len(X_xor)):
    pred = predictions[i][0]
    actual = y_xor[i][0]
    symbol = "✓" if pred == actual else "✗"
    print(f"  Input: {X_xor[i]} → Predicted: {pred}, Actual: {actual} {symbol}")

# Plot training loss
plt.figure(figsize=(10, 6))
plt.plot(losses, linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Loss (MSE)')
plt.title('Training Loss Over Time')
plt.grid(True, alpha=0.3)
plt.savefig('05_neural_networks_scratch/plot2_training_loss.png', dpi=100, bbox_inches='tight')
plt.close()
print("\nSaved: plot2_training_loss.png")

# ============================================================================
# 4. REALISTIC EXAMPLE: CLASSIFICATION
# ============================================================================
print("\n\n4. Realistic Example: Binary Classification")
print("-" * 40)

# Generate synthetic dataset (two classes)
np.random.seed(42)
n_samples = 200

# Class 0: centered at (-1, -1)
X_class0 = np.random.randn(n_samples // 2, 2) * 0.5 + np.array([-1, -1])
y_class0 = np.zeros((n_samples // 2, 1))

# Class 1: centered at (1, 1)
X_class1 = np.random.randn(n_samples // 2, 2) * 0.5 + np.array([1, 1])
y_class1 = np.ones((n_samples // 2, 1))

# Combine
X_data = np.vstack([X_class0, X_class1])
y_data = np.vstack([y_class0, y_class1])

# Shuffle
indices = np.random.permutation(n_samples)
X_data = X_data[indices]
y_data = y_data[indices]

print(f"Generated {n_samples} samples")
print(f"Features shape: {X_data.shape}")
print(f"Labels shape: {y_data.shape}")

# Visualize data
plt.figure(figsize=(10, 6))
plt.scatter(X_class0[:, 0], X_class0[:, 1], c='blue', label='Class 0', alpha=0.6)
plt.scatter(X_class1[:, 0], X_class1[:, 1], c='red', label='Class 1', alpha=0.6)
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title('Binary Classification Dataset')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('05_neural_networks_scratch/plot3_dataset.png', dpi=100, bbox_inches='tight')
plt.close()
print("Saved: plot3_dataset.png")

# Train-test split
split = int(0.8 * n_samples)
X_train, X_test = X_data[:split], X_data[split:]
y_train, y_test = y_data[:split], y_data[split:]

print(f"\nTraining samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

# Create and train network
print("\nTraining neural network...")
nn_classifier = NeuralNetwork(input_size=2, hidden_size=8, output_size=1, learning_rate=0.3)
losses = nn_classifier.train(X_train, y_train, epochs=2000, verbose=False)

# Print final results
final_loss = losses[-1]
train_pred = nn_classifier.predict(X_train)
test_pred = nn_classifier.predict(X_test)

train_accuracy = np.mean(train_pred == y_train) * 100
test_accuracy = np.mean(test_pred == y_test) * 100

print(f"\nFinal Loss: {final_loss:.6f}")
print(f"Training Accuracy: {train_accuracy:.2f}%")
print(f"Test Accuracy: {test_accuracy:.2f}%")

# Visualize decision boundary
plt.figure(figsize=(12, 5))

# Plot 1: Training loss
plt.subplot(1, 2, 1)
plt.plot(losses, linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Progress')
plt.grid(True, alpha=0.3)

# Plot 2: Decision boundary
plt.subplot(1, 2, 2)

# Create mesh
x_min, x_max = X_data[:, 0].min() - 1, X_data[:, 0].max() + 1
y_min, y_max = X_data[:, 1].min() - 1, X_data[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 100),
                     np.linspace(y_min, y_max, 100))

# Predict for mesh
Z = nn_classifier.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# Plot decision boundary
plt.contourf(xx, yy, Z, alpha=0.3, cmap='RdBu')
plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test.ravel(), cmap='RdBu',
            edgecolors='black', s=50, label='Test Data')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title(f'Decision Boundary (Test Accuracy: {test_accuracy:.1f}%)')
plt.legend()

plt.tight_layout()
plt.savefig('05_neural_networks_scratch/plot4_results.png', dpi=100, bbox_inches='tight')
plt.close()
print("Saved: plot4_results.png")

# ============================================================================
# KEY TAKEAWAYS
# ============================================================================
print("\n\n" + "=" * 60)
print("KEY TAKEAWAYS")
print("=" * 60)
print("""
NEURAL NETWORK FUNDAMENTALS:

1. Architecture:
   Input Layer → Hidden Layer(s) → Output Layer
   - Each layer has neurons with weights and biases

2. Forward Pass:
   - Multiply inputs by weights, add bias
   - Apply activation function
   - Pass to next layer
   - Get predictions at output

3. Activation Functions:
   - Add non-linearity (allows learning complex patterns)
   - Sigmoid: outputs 0-1 (good for probabilities)
   - ReLU: outputs 0 or input (fast, popular)

4. Learning Process:
   a. Forward pass: Make predictions
   b. Calculate error: Compare with true labels
   c. Backward pass: Compute gradients
   d. Update weights: Reduce error
   e. Repeat for many epochs

5. Backpropagation:
   - Chain rule from calculus
   - Propagates error backwards through network
   - Updates each weight based on its contribution to error

6. Hyperparameters:
   - Learning rate: How fast to update weights
   - Hidden layer size: Network capacity
   - Epochs: Number of training iterations

7. Why Neural Networks?
   ✓ Learn non-linear patterns
   ✓ Automatic feature learning
   ✓ Scale to large datasets
   ✓ Work with images, text, audio

8. Challenges:
   - Need lots of data
   - Computationally expensive
   - Many hyperparameters to tune
   - Can overfit
   - "Black box" (hard to interpret)

WHAT WE BUILT:
- A fully functional neural network from scratch
- Understanding of forward/backward propagation
- Practical experience with training

IN PRACTICE:
- Use frameworks: PyTorch, TensorFlow
- They handle gradients, GPU acceleration, optimization
- But now you understand what's happening under the hood!

NEXT: Move to 06_deep_learning_pytorch/ to learn modern deep learning!
""")
