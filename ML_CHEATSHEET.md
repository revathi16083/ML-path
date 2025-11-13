# Machine Learning Cheat Sheet

Quick reference for common ML operations and concepts.

## NumPy Essentials

```python
import numpy as np

# Creating arrays
arr = np.array([1, 2, 3])
zeros = np.zeros((3, 3))
ones = np.ones((2, 4))
random = np.random.rand(2, 3)
arange = np.arange(0, 10, 2)  # [0, 2, 4, 6, 8]
linspace = np.linspace(0, 1, 5)  # 5 evenly spaced values

# Array operations
arr + 5                    # Add 5 to all elements
arr * 2                    # Multiply all by 2
arr1 + arr2                # Element-wise addition
arr1 * arr2                # Element-wise multiplication
arr1 @ arr2                # Matrix multiplication (dot product)

# Statistics
np.mean(arr)               # Average
np.std(arr)                # Standard deviation
np.min(arr), np.max(arr)   # Min and max
np.sum(arr)                # Sum of all elements
np.argmax(arr)             # Index of maximum value

# Reshaping
arr.reshape(3, 4)          # Change shape to 3x4
arr.flatten()              # Flatten to 1D
arr.T                      # Transpose

# Indexing
arr[0]                     # First element
arr[-1]                    # Last element
arr[1:4]                   # Slice from index 1 to 3
arr[arr > 5]               # Boolean indexing

# Data normalization
normalized = (arr - np.min(arr)) / (np.max(arr) - np.min(arr))  # 0-1 range
standardized = (arr - np.mean(arr)) / np.std(arr)  # Mean=0, Std=1
```

## Pandas Essentials

```python
import pandas as pd

# Creating DataFrames
df = pd.DataFrame({'A': [1, 2], 'B': [3, 4]})
df = pd.read_csv('file.csv')
df = pd.read_excel('file.xlsx')

# Viewing data
df.head(5)                 # First 5 rows
df.tail(5)                 # Last 5 rows
df.info()                  # Column types and missing values
df.describe()              # Statistical summary
df.shape                   # (rows, columns)

# Selecting data
df['column']               # Single column
df[['col1', 'col2']]       # Multiple columns
df.iloc[0]                 # First row by index
df.iloc[0:5]               # First 5 rows
df[df['age'] > 25]         # Filter rows

# Adding/modifying columns
df['new_col'] = df['col1'] * 2
df['category'] = df['value'].apply(lambda x: 'high' if x > 10 else 'low')

# Grouping and aggregation
df.groupby('category')['value'].mean()
df.groupby('category').agg({'value': ['mean', 'sum', 'count']})

# Handling missing data
df.isnull().sum()          # Count missing values
df.dropna()                # Drop rows with missing values
df.fillna(0)               # Fill missing with 0
df.fillna(df.mean())       # Fill with column mean

# Saving data
df.to_csv('output.csv', index=False)
```

## Matplotlib Essentials

```python
import matplotlib.pyplot as plt

# Line plot
plt.plot(x, y, label='Line', linewidth=2, color='blue')
plt.xlabel('X Label')
plt.ylabel('Y Label')
plt.title('Title')
plt.legend()
plt.grid(True)
plt.show()

# Scatter plot
plt.scatter(x, y, alpha=0.5, s=50, c='red')

# Bar chart
plt.bar(categories, values, color='green')

# Histogram
plt.hist(data, bins=30, alpha=0.7, edgecolor='black')

# Multiple subplots
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes[0, 0].plot(x, y)
axes[0, 1].scatter(x, y)

# Save figure
plt.savefig('plot.png', dpi=100, bbox_inches='tight')
```

## Scikit-learn Essentials

```python
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

# Classification
model = LogisticRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

# Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
```

## PyTorch Essentials

```python
import torch
import torch.nn as nn
import torch.optim as optim

# Tensors
x = torch.tensor([1.0, 2.0, 3.0])
x = torch.zeros(3, 3)
x = torch.rand(2, 3)
x = torch.randn(2, 3)  # Normal distribution

# GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
x = x.to(device)

# Neural Network
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(10, 20)
        self.fc2 = nn.Linear(20, 2)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = Net()

# Training loop
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

for epoch in range(num_epochs):
    for batch_x, batch_y in dataloader:
        # Forward pass
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# Save/Load
torch.save(model.state_dict(), 'model.pth')
model.load_state_dict(torch.load('model.pth'))
```

## Common ML Workflow

```python
# 1. Load data
import pandas as pd
df = pd.read_csv('data.csv')

# 2. Explore data
print(df.head())
print(df.describe())
print(df.isnull().sum())

# 3. Prepare features and target
X = df.drop('target', axis=1)
y = df['target']

# 4. Handle missing values
X = X.fillna(X.mean())

# 5. Train-test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Normalize (optional but recommended)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)  # Use same scaler!

# 7. Train model
from sklearn.linear_model import LogisticRegression
model = LogisticRegression()
model.fit(X_train, y_train)

# 8. Evaluate
from sklearn.metrics import accuracy_score, classification_report
predictions = model.predict(X_test)
print(f"Accuracy: {accuracy_score(y_test, predictions):.3f}")
print(classification_report(y_test, predictions))

# 9. Make predictions on new data
new_data = scaler.transform(new_data)  # Don't forget to scale!
predictions = model.predict(new_data)
```

## Key Concepts

### Overfitting vs Underfitting
- **Underfitting**: Model too simple, poor performance on both train and test
- **Overfitting**: Model too complex, great on train, poor on test
- **Solution**: Cross-validation, regularization, more data

### Bias-Variance Tradeoff
- **High Bias**: Underfitting, model is too simple
- **High Variance**: Overfitting, model is too complex
- **Goal**: Balance both

### Model Evaluation Metrics

**Regression:**
- MSE (Mean Squared Error): Lower is better
- RMSE (Root MSE): Same units as target
- R² Score: 0 to 1, higher is better

**Classification:**
- Accuracy: Correct predictions / Total predictions
- Precision: True Positives / (True Positives + False Positives)
- Recall: True Positives / (True Positives + False Negatives)
- F1 Score: Harmonic mean of precision and recall

### Data Preprocessing

```python
# Normalization (0-1 range)
from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# Standardization (mean=0, std=1)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Encoding categorical variables
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# One-hot encoding
df_encoded = pd.get_dummies(df, columns=['category'])
```

## Debugging Tips

```python
# Check shapes
print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

# Check for NaN
print(f"NaN count: {np.isnan(X).sum()}")
print(f"NaN count: {df.isnull().sum()}")

# Check data types
print(df.dtypes)

# Visualize distribution
plt.hist(y, bins=30)
plt.show()

# Check class balance
print(y.value_counts())

# PyTorch tensor info
print(f"Tensor device: {x.device}")
print(f"Tensor dtype: {x.dtype}")
print(f"Requires grad: {x.requires_grad}")

# Check gradients
for name, param in model.named_parameters():
    if param.grad is not None:
        print(f"{name}: {param.grad.norm().item()}")
```

## Common Errors and Solutions

### Shape Mismatch
```python
# Error: Expected input of shape (batch, 10) but got (batch, 5)
# Solution: Check input dimensions match model expectations
print(f"Input shape: {x.shape}")
print(f"Expected: (batch_size, 10)")
```

### NaN in Loss
```python
# Causes: Learning rate too high, exploding gradients, division by zero
# Solutions:
# 1. Lower learning rate
optimizer = optim.Adam(model.parameters(), lr=0.0001)
# 2. Gradient clipping
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
# 3. Check for NaN in data
assert not torch.isnan(x).any()
```

### CUDA Out of Memory
```python
# Solutions:
# 1. Reduce batch size
batch_size = 16  # Try smaller
# 2. Clear cache
torch.cuda.empty_cache()
# 3. Use gradient accumulation
# 4. Use mixed precision training
```

## Quick Tests

```python
# Test if code runs
x = torch.randn(1, 10)
output = model(x)
print(f"Output shape: {output.shape}")  # Should be (1, num_classes)

# Test train/test split
print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
assert len(X_train) + len(X_test) == len(X)

# Test data loader
for batch_x, batch_y in dataloader:
    print(f"Batch X: {batch_x.shape}, Batch y: {batch_y.shape}")
    break  # Just test first batch
```

## Remember

1. **Always** split train/test before any preprocessing
2. **Never** fit scalers on test data
3. **Always** use same preprocessing for train and test
4. **Check** shapes constantly
5. **Visualize** data before modeling
6. **Start simple** then increase complexity
7. **Monitor** both train and validation metrics
8. **Save** models and results
9. **Document** hyperparameters and results
10. **Reproduce** with random seeds

```python
# Set all random seeds for reproducibility
import random
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)
```
