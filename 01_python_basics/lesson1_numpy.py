"""
Lesson 1: NumPy Fundamentals
=============================
NumPy is the foundation of ML in Python. It provides fast array operations
that are essential for working with data and implementing algorithms.
"""

import numpy as np

print("=" * 60)
print("LESSON 1: NumPy Fundamentals")
print("=" * 60)

# ============================================================================
# 1. CREATING ARRAYS
# ============================================================================
print("\n1. Creating Arrays")
print("-" * 40)

# From Python list
list_data = [1, 2, 3, 4, 5]
array_1d = np.array(list_data)
print(f"1D Array: {array_1d}")
print(f"Shape: {array_1d.shape}")  # (5,) means 5 elements in 1 dimension

# 2D Array (like a matrix or spreadsheet)
array_2d = np.array([[1, 2, 3],
                     [4, 5, 6]])
print(f"\n2D Array:\n{array_2d}")
print(f"Shape: {array_2d.shape}")  # (2, 3) means 2 rows, 3 columns

# Special arrays
zeros = np.zeros((3, 3))  # 3x3 array of zeros
ones = np.ones((2, 4))     # 2x4 array of ones
identity = np.eye(3)       # 3x3 identity matrix
random_array = np.random.rand(2, 3)  # Random values between 0 and 1

print(f"\nZeros:\n{zeros}")
print(f"\nOnes:\n{ones}")
print(f"\nIdentity:\n{identity}")
print(f"\nRandom:\n{random_array}")

# ============================================================================
# 2. ARRAY OPERATIONS
# ============================================================================
print("\n\n2. Array Operations")
print("-" * 40)

a = np.array([1, 2, 3, 4])
b = np.array([10, 20, 30, 40])

# Element-wise operations (operates on each element)
print(f"a = {a}")
print(f"b = {b}")
print(f"a + b = {a + b}")      # [11, 22, 33, 44]
print(f"a * b = {a * b}")      # [10, 40, 90, 160]
print(f"a ** 2 = {a ** 2}")    # [1, 4, 9, 16] (squaring)

# Scalar operations
print(f"a * 5 = {a * 5}")      # Multiply all elements by 5
print(f"a + 10 = {a + 10}")    # Add 10 to all elements

# ============================================================================
# 3. USEFUL FUNCTIONS
# ============================================================================
print("\n\n3. Useful Functions")
print("-" * 40)

data = np.array([10, 20, 30, 40, 50])
print(f"Data: {data}")
print(f"Sum: {np.sum(data)}")          # 150
print(f"Mean: {np.mean(data)}")        # 30.0
print(f"Standard Deviation: {np.std(data):.2f}")  # Measure of spread
print(f"Min: {np.min(data)}")          # 10
print(f"Max: {np.max(data)}")          # 50
print(f"Index of max: {np.argmax(data)}")  # 4 (position of 50)

# ============================================================================
# 4. INDEXING AND SLICING
# ============================================================================
print("\n\n4. Indexing and Slicing")
print("-" * 40)

arr = np.array([0, 10, 20, 30, 40, 50])
print(f"Array: {arr}")
print(f"First element: {arr[0]}")      # 0
print(f"Last element: {arr[-1]}")      # 50
print(f"First 3 elements: {arr[:3]}")  # [0, 10, 20]
print(f"Elements 2 to 4: {arr[2:5]}")  # [20, 30, 40]

# 2D indexing
matrix = np.array([[1, 2, 3],
                   [4, 5, 6],
                   [7, 8, 9]])
print(f"\nMatrix:\n{matrix}")
print(f"Element at row 1, col 2: {matrix[1, 2]}")  # 6
print(f"First row: {matrix[0, :]}")                # [1, 2, 3]
print(f"Second column: {matrix[:, 1]}")            # [2, 5, 8]

# ============================================================================
# 5. RESHAPING
# ============================================================================
print("\n\n5. Reshaping Arrays")
print("-" * 40)

# Create array from 0 to 11
arr = np.arange(12)  # [0, 1, 2, ..., 11]
print(f"Original: {arr}")

# Reshape to 3x4 matrix
reshaped = arr.reshape(3, 4)
print(f"\nReshaped to 3x4:\n{reshaped}")

# Reshape to 4x3 matrix
reshaped2 = arr.reshape(4, 3)
print(f"\nReshaped to 4x3:\n{reshaped2}")

# ============================================================================
# 6. LINEAR ALGEBRA BASICS (Important for ML!)
# ============================================================================
print("\n\n6. Linear Algebra Operations")
print("-" * 40)

# Dot product (matrix multiplication)
# This is FUNDAMENTAL to machine learning!
A = np.array([[1, 2],
              [3, 4]])
B = np.array([[5, 6],
              [7, 8]])

print(f"Matrix A:\n{A}")
print(f"\nMatrix B:\n{B}")

# Matrix multiplication
C = np.dot(A, B)  # or A @ B
print(f"\nA @ B (matrix multiplication):\n{C}")

# Transpose (flip rows and columns)
print(f"\nA transposed:\n{A.T}")

# ============================================================================
# 7. PRACTICAL EXAMPLE: Normalizing Data
# ============================================================================
print("\n\n7. Practical Example: Data Normalization")
print("-" * 40)

# Imagine these are test scores
scores = np.array([85, 90, 78, 92, 88, 76, 95, 89])
print(f"Original scores: {scores}")

# Normalize to 0-1 range (common in ML)
# Formula: (x - min) / (max - min)
min_score = np.min(scores)
max_score = np.max(scores)
normalized = (scores - min_score) / (max_score - min_score)
print(f"Normalized (0-1): {normalized}")

# Standardize (mean=0, std=1) - also very common in ML
# Formula: (x - mean) / std
mean = np.mean(scores)
std = np.std(scores)
standardized = (scores - mean) / std
print(f"Standardized (mean=0, std=1): {standardized}")
print(f"New mean: {np.mean(standardized):.6f}")  # Should be ~0
print(f"New std: {np.std(standardized):.6f}")    # Should be ~1

# ============================================================================
# KEY TAKEAWAYS
# ============================================================================
print("\n\n" + "=" * 60)
print("KEY TAKEAWAYS")
print("=" * 60)
print("""
1. NumPy arrays are faster than Python lists for numerical operations
2. Operations work element-wise by default
3. Arrays have shapes (dimensions)
4. Indexing: arr[row, col] for 2D arrays
5. Matrix operations (dot product) are crucial for ML
6. Data normalization/standardization is important preprocessing

NEXT: Run this file, experiment with values, then move to lesson2_pandas.py
""")
