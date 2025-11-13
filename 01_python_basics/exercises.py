"""
Practice Exercises: Python & ML Foundations
============================================
Complete these exercises to reinforce your learning.
Solutions are at the bottom (try not to peek!).
"""

import numpy as np
import pandas as pd

print("=" * 60)
print("PRACTICE EXERCISES")
print("=" * 60)

# ============================================================================
# EXERCISE 1: NumPy Basics
# ============================================================================
print("\n" + "=" * 60)
print("EXERCISE 1: NumPy Array Operations")
print("=" * 60)
print("""
Task: Create a 1D array of numbers from 0 to 20, then:
a) Find all even numbers
b) Calculate the mean and standard deviation
c) Reshape it to a 3x7 matrix
d) Find the maximum value in each column
""")

# YOUR CODE HERE:
# arr = ...


# ============================================================================
# EXERCISE 2: Pandas Data Manipulation
# ============================================================================
print("\n" + "=" * 60)
print("EXERCISE 2: Pandas DataFrame")
print("=" * 60)
print("""
Task: Create a DataFrame with this data and answer questions:

Students:
- Name: [Alice, Bob, Charlie, Diana, Eve]
- Math: [85, 92, 78, 95, 88]
- Science: [90, 85, 88, 92, 95]
- English: [88, 90, 85, 90, 92]

Questions:
a) Who has the highest average score?
b) What is the average score for each subject?
c) How many students scored above 90 in Math?
d) Add a 'Total' column with the sum of all subjects
""")

# YOUR CODE HERE:
# data = {...}
# df = pd.DataFrame(data)


# ============================================================================
# EXERCISE 3: Data Normalization
# ============================================================================
print("\n" + "=" * 60)
print("EXERCISE 3: Data Normalization")
print("=" * 60)
print("""
Task: Given house prices in thousands:
prices = [150, 200, 175, 300, 225, 190, 210]

Normalize these to 0-1 range using:
normalized = (x - min) / (max - min)

Then create a function that can normalize any list of numbers.
""")

# YOUR CODE HERE:
# prices = [150, 200, 175, 300, 225, 190, 210]
# def normalize(data):
#     ...


# ============================================================================
# EXERCISE 4: Simple Statistics
# ============================================================================
print("\n" + "=" * 60)
print("EXERCISE 4: Calculate Statistics")
print("=" * 60)
print("""
Task: Write a function that takes a list of numbers and returns
a dictionary with:
- mean
- median
- std (standard deviation)
- min
- max

Test it with: [23, 45, 67, 12, 89, 34, 56, 78, 90, 23]
""")

# YOUR CODE HERE:
# def calculate_statistics(numbers):
#     ...


# ============================================================================
# EXERCISE 5: Train-Test Split
# ============================================================================
print("\n" + "=" * 60)
print("EXERCISE 5: Train-Test Split Function")
print("=" * 60)
print("""
Task: Write a function that splits data into train and test sets.

Function signature:
def train_test_split(X, y, test_size=0.2):
    '''
    X: features (list or array)
    y: labels (list or array)
    test_size: fraction for test set (default 0.2)

    Returns: X_train, X_test, y_train, y_test
    '''

Test with:
X = list(range(100))
y = [i * 2 for i in range(100)]
""")

# YOUR CODE HERE:
# def train_test_split(X, y, test_size=0.2):
#     ...


# ============================================================================
# EXERCISE 6: Simple Classification
# ============================================================================
print("\n" + "=" * 60)
print("EXERCISE 6: Simple Classifier")
print("=" * 60)
print("""
Task: Create a simple classifier for exam pass/fail:
- Input: study_hours (number)
- Rule: Pass if study_hours >= 5, else Fail
- Test with: [3, 5, 7, 2, 6, 4, 8, 1, 9, 5]

Calculate accuracy by comparing with actual results:
actual = [0, 1, 1, 0, 1, 0, 1, 0, 1, 1]  (0=Fail, 1=Pass)
""")

# YOUR CODE HERE:
# def predict_pass_fail(study_hours):
#     ...


# ============================================================================
# EXERCISE 7: Feature Engineering
# ============================================================================
print("\n" + "=" * 60)
print("EXERCISE 7: Create New Features")
print("=" * 60)
print("""
Task: Given a DataFrame of students:

data = {
    'height_cm': [165, 170, 180, 155, 175],
    'weight_kg': [60, 70, 80, 50, 75]
}

Add these new features:
a) BMI = weight_kg / (height_cm/100)²
b) height_category: 'Short' (<165), 'Average' (165-175), 'Tall' (>175)
c) weight_category: 'Light' (<60), 'Normal' (60-75), 'Heavy' (>75)
""")

# YOUR CODE HERE:
# data = {...}
# df = pd.DataFrame(data)


# ============================================================================
# EXERCISE 8: Correlation Analysis
# ============================================================================
print("\n" + "=" * 60)
print("EXERCISE 8: Find Correlations")
print("=" * 60)
print("""
Task: Create random data and find correlations:

np.random.seed(42)
Create 100 samples of:
- x1: random values 0-10
- x2: x1 + random noise (should be correlated)
- x3: independent random values (not correlated)
- y: 2*x1 + 3*x2 + noise

Calculate correlation matrix and identify:
a) Which feature has highest correlation with y?
b) Are x1 and x2 correlated?
""")

# YOUR CODE HERE:
# np.random.seed(42)
# ...


# ============================================================================
# SOLUTIONS BELOW - TRY NOT TO PEEK!
# ============================================================================

print("\n\n" + "=" * 60)
print("SOLUTIONS")
print("=" * 60)
print("(Scroll down to see solutions...)")
print("\n" * 5)

# ============================================================================
# SOLUTION 1: NumPy Basics
# ============================================================================
print("SOLUTION 1: NumPy Array Operations")
print("-" * 40)

arr = np.arange(21)
print(f"Array: {arr}")

evens = arr[arr % 2 == 0]
print(f"a) Even numbers: {evens}")

print(f"b) Mean: {np.mean(arr):.2f}, Std: {np.std(arr):.2f}")

reshaped = arr.reshape(3, 7)
print(f"c) Reshaped to 3x7:\n{reshaped}")

col_max = np.max(reshaped, axis=0)
print(f"d) Max in each column: {col_max}")

# ============================================================================
# SOLUTION 2: Pandas Data Manipulation
# ============================================================================
print("\n\nSOLUTION 2: Pandas DataFrame")
print("-" * 40)

data = {
    'Name': ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve'],
    'Math': [85, 92, 78, 95, 88],
    'Science': [90, 85, 88, 92, 95],
    'English': [88, 90, 85, 90, 92]
}
df = pd.DataFrame(data)
print(df)

df['Average'] = df[['Math', 'Science', 'English']].mean(axis=1)
best_student = df.loc[df['Average'].idxmax(), 'Name']
print(f"\na) Highest average: {best_student} ({df['Average'].max():.2f})")

subject_avgs = df[['Math', 'Science', 'English']].mean()
print(f"\nb) Subject averages:\n{subject_avgs}")

high_math = len(df[df['Math'] > 90])
print(f"\nc) Students with Math > 90: {high_math}")

df['Total'] = df[['Math', 'Science', 'English']].sum(axis=1)
print(f"\nd) With Total column:\n{df}")

# ============================================================================
# SOLUTION 3: Data Normalization
# ============================================================================
print("\n\nSOLUTION 3: Data Normalization")
print("-" * 40)

def normalize(data):
    """Normalize data to 0-1 range"""
    data = np.array(data)
    min_val = np.min(data)
    max_val = np.max(data)
    return (data - min_val) / (max_val - min_val)

prices = [150, 200, 175, 300, 225, 190, 210]
normalized_prices = normalize(prices)
print(f"Original prices: {prices}")
print(f"Normalized: {normalized_prices}")

# ============================================================================
# SOLUTION 4: Simple Statistics
# ============================================================================
print("\n\nSOLUTION 4: Calculate Statistics")
print("-" * 40)

def calculate_statistics(numbers):
    """Calculate various statistics"""
    numbers = np.array(numbers)
    return {
        'mean': np.mean(numbers),
        'median': np.median(numbers),
        'std': np.std(numbers),
        'min': np.min(numbers),
        'max': np.max(numbers)
    }

test_data = [23, 45, 67, 12, 89, 34, 56, 78, 90, 23]
stats = calculate_statistics(test_data)
print(f"Data: {test_data}")
print(f"Statistics:")
for key, value in stats.items():
    print(f"  {key}: {value:.2f}")

# ============================================================================
# SOLUTION 5: Train-Test Split
# ============================================================================
print("\n\nSOLUTION 5: Train-Test Split Function")
print("-" * 40)

def train_test_split(X, y, test_size=0.2):
    """Split data into train and test sets"""
    split_idx = int(len(X) * (1 - test_size))
    X_train = X[:split_idx]
    X_test = X[split_idx:]
    y_train = y[:split_idx]
    y_test = y[split_idx:]
    return X_train, X_test, y_train, y_test

X = list(range(100))
y = [i * 2 for i in range(100)]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
print(f"Total samples: {len(X)}")
print(f"Train size: {len(X_train)}")
print(f"Test size: {len(X_test)}")
print(f"First 5 train X: {X_train[:5]}")
print(f"First 5 test X: {X_test[:5]}")

# ============================================================================
# SOLUTION 6: Simple Classification
# ============================================================================
print("\n\nSOLUTION 6: Simple Classifier")
print("-" * 40)

def predict_pass_fail(study_hours):
    """Predict pass (1) or fail (0) based on study hours"""
    return 1 if study_hours >= 5 else 0

study_hours = [3, 5, 7, 2, 6, 4, 8, 1, 9, 5]
actual = [0, 1, 1, 0, 1, 0, 1, 0, 1, 1]

predictions = [predict_pass_fail(h) for h in study_hours]
correct = sum(p == a for p, a in zip(predictions, actual))
accuracy = correct / len(actual)

print(f"Study hours: {study_hours}")
print(f"Predictions: {predictions}")
print(f"Actual:      {actual}")
print(f"Accuracy:    {accuracy:.2%}")

# ============================================================================
# SOLUTION 7: Feature Engineering
# ============================================================================
print("\n\nSOLUTION 7: Create New Features")
print("-" * 40)

data = {
    'height_cm': [165, 170, 180, 155, 175],
    'weight_kg': [60, 70, 80, 50, 75]
}
df = pd.DataFrame(data)

# BMI
df['BMI'] = df['weight_kg'] / (df['height_cm'] / 100) ** 2

# Height category
def categorize_height(h):
    if h < 165:
        return 'Short'
    elif h <= 175:
        return 'Average'
    else:
        return 'Tall'

df['height_category'] = df['height_cm'].apply(categorize_height)

# Weight category
def categorize_weight(w):
    if w < 60:
        return 'Light'
    elif w <= 75:
        return 'Normal'
    else:
        return 'Heavy'

df['weight_category'] = df['weight_kg'].apply(categorize_weight)

print(df)

# ============================================================================
# SOLUTION 8: Correlation Analysis
# ============================================================================
print("\n\nSOLUTION 8: Find Correlations")
print("-" * 40)

np.random.seed(42)
n = 100

x1 = np.random.uniform(0, 10, n)
x2 = x1 + np.random.randn(n) * 0.5  # Correlated with x1
x3 = np.random.uniform(0, 10, n)     # Independent
y = 2 * x1 + 3 * x2 + np.random.randn(n) * 2

df = pd.DataFrame({
    'x1': x1,
    'x2': x2,
    'x3': x3,
    'y': y
})

corr = df.corr()
print("Correlation matrix:")
print(corr)

print(f"\na) Highest correlation with y:")
y_corr = corr['y'].drop('y')
print(f"   {y_corr.idxmax()}: {y_corr.max():.3f}")

print(f"\nb) Correlation between x1 and x2: {corr.loc['x1', 'x2']:.3f}")
print(f"   They are {'strongly' if abs(corr.loc['x1', 'x2']) > 0.7 else 'moderately'} correlated")

# ============================================================================
# FINAL MESSAGE
# ============================================================================
print("\n\n" + "=" * 60)
print("CONGRATULATIONS!")
print("=" * 60)
print("""
You've completed the Python fundamentals exercises!

If you solved most of these, you're ready for:
- Phase 2: Supervised Learning
- Phase 3: Neural Networks

Key skills you've practiced:
✓ NumPy array operations
✓ Pandas data manipulation
✓ Data normalization and preprocessing
✓ Statistical analysis
✓ Feature engineering
✓ Basic classification concepts

NEXT STEPS:
1. Review any exercises you found difficult
2. Move to 02_supervised_learning/ folder
3. Start with simple linear regression

Keep practicing - ML is learned by doing! 🚀
""")
