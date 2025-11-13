"""
Lesson: Linear Regression
==========================
Linear regression is the simplest ML algorithm. It finds a straight line
(or hyperplane) that best fits the data to make predictions.

Use case: Predicting continuous numerical values
Example: House prices, temperature, sales forecasting
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

print("=" * 60)
print("LINEAR REGRESSION")
print("=" * 60)

# ============================================================================
# 1. THE CONCEPT
# ============================================================================
print("\n1. Understanding Linear Regression")
print("-" * 40)
print("""
Linear Regression finds the best-fit line: y = mx + b

Where:
- y = predicted value
- m = slope (how much y changes when x increases)
- x = input feature
- b = intercept (y value when x=0)

Goal: Find m and b that minimize prediction errors
""")

# ============================================================================
# 2. SIMPLE EXAMPLE: Predicting Test Scores from Study Hours
# ============================================================================
print("\n2. Simple Example: Study Hours vs Test Scores")
print("-" * 40)

# Create sample data
np.random.seed(42)
study_hours = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
# True relationship: score = 50 + 5*hours + noise
test_scores = 50 + 5 * study_hours + np.random.randn(10) * 3

print(f"Study Hours: {study_hours}")
print(f"Test Scores: {test_scores.round(1)}")

# Visualize the data
plt.figure(figsize=(10, 6))
plt.scatter(study_hours, test_scores, color='blue', s=100, alpha=0.6, label='Actual Data')
plt.xlabel('Study Hours')
plt.ylabel('Test Score')
plt.title('Study Hours vs Test Scores')
plt.grid(True, alpha=0.3)
plt.legend()
plt.savefig('02_supervised_learning/plot1_data.png', dpi=100, bbox_inches='tight')
plt.close()
print("\nSaved: plot1_data.png")

# ============================================================================
# 3. TRAINING THE MODEL
# ============================================================================
print("\n3. Training Linear Regression Model")
print("-" * 40)

# Reshape data for sklearn (needs 2D array)
X = study_hours.reshape(-1, 1)  # Features (2D)
y = test_scores                  # Target (1D)

# Create and train model
model = LinearRegression()
model.fit(X, y)

# Get learned parameters
slope = model.coef_[0]
intercept = model.intercept_

print(f"Learned equation: y = {slope:.2f}x + {intercept:.2f}")
print(f"Interpretation: Each study hour increases score by {slope:.2f} points")

# ============================================================================
# 4. MAKING PREDICTIONS
# ============================================================================
print("\n4. Making Predictions")
print("-" * 40)

# Predict for new values
new_hours = np.array([[3], [7], [11]])  # 3, 7, and 11 hours
predictions = model.predict(new_hours)

print("Predictions for new study hours:")
for hours, score in zip(new_hours.flatten(), predictions):
    print(f"  {hours} hours → {score:.1f} points")

# ============================================================================
# 5. EVALUATING THE MODEL
# ============================================================================
print("\n5. Evaluating Model Performance")
print("-" * 40)

# Predict on training data
y_pred = model.predict(X)

# Calculate metrics
mse = mean_squared_error(y, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y, y_pred)

print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R² Score: {r2:.3f}")
print("""
Metrics explained:
- RMSE: Average prediction error (lower is better)
- R² Score: How well model fits data (0 to 1, higher is better)
  - 1.0 = perfect fit
  - 0.0 = model no better than predicting mean
""")

# Visualize predictions
plt.figure(figsize=(10, 6))
plt.scatter(study_hours, test_scores, color='blue', s=100, alpha=0.6, label='Actual')
plt.plot(study_hours, y_pred, color='red', linewidth=2, label='Predicted (Best Fit Line)')
plt.xlabel('Study Hours')
plt.ylabel('Test Score')
plt.title(f'Linear Regression Fit (R² = {r2:.3f})')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('02_supervised_learning/plot2_fit.png', dpi=100, bbox_inches='tight')
plt.close()
print("\nSaved: plot2_fit.png")

# ============================================================================
# 6. REALISTIC EXAMPLE: House Price Prediction
# ============================================================================
print("\n6. Realistic Example: House Price Prediction")
print("-" * 40)

# Generate synthetic house data
np.random.seed(42)
n_samples = 100

# Features: size (sq ft), bedrooms, age (years)
house_size = np.random.uniform(1000, 3000, n_samples)
bedrooms = np.random.randint(2, 6, n_samples)
house_age = np.random.uniform(0, 30, n_samples)

# Price formula: base + size_factor + bedroom_factor - age_penalty + noise
price = (
    100000 +
    150 * house_size +
    20000 * bedrooms -
    2000 * house_age +
    np.random.randn(n_samples) * 25000
)

# Combine features
X_houses = np.column_stack([house_size, bedrooms, house_age])
y_price = price

print(f"Dataset: {n_samples} houses")
print(f"Features: Size (sq ft), Bedrooms, Age (years)")
print(f"\nFirst 5 houses:")
for i in range(5):
    print(f"  House {i+1}: {X_houses[i, 0]:.0f} sq ft, {X_houses[i, 1]} beds, " +
          f"{X_houses[i, 2]:.0f} years old → ${y_price[i]:,.0f}")

# ============================================================================
# 7. TRAIN-TEST SPLIT (CRITICAL!)
# ============================================================================
print("\n7. Splitting Data: Train vs Test")
print("-" * 40)
print("""
IMPORTANT: Never test on training data!
- Training set: Used to learn patterns (80%)
- Test set: Used to evaluate performance (20%)

This simulates how model performs on unseen real-world data.
""")

X_train, X_test, y_train, y_test = train_test_split(
    X_houses, y_price, test_size=0.2, random_state=42
)

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

# ============================================================================
# 8. TRAIN AND EVALUATE
# ============================================================================
print("\n8. Training on Train Set, Evaluating on Test Set")
print("-" * 40)

# Train model
model_houses = LinearRegression()
model_houses.fit(X_train, y_train)

# Evaluate on both sets
train_pred = model_houses.predict(X_train)
test_pred = model_houses.predict(X_test)

train_r2 = r2_score(y_train, train_pred)
test_r2 = r2_score(y_test, test_pred)
train_rmse = np.sqrt(mean_squared_error(y_train, train_pred))
test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))

print(f"Training R²: {train_r2:.3f}")
print(f"Test R²: {test_r2:.3f}")
print(f"Training RMSE: ${train_rmse:,.0f}")
print(f"Test RMSE: ${test_rmse:,.0f}")

if abs(train_r2 - test_r2) < 0.1:
    print("\n✓ Good! Train and test scores are similar (no overfitting)")
else:
    print("\n⚠ Warning: Large difference suggests overfitting")

# Feature importance
feature_names = ['Size', 'Bedrooms', 'Age']
coefficients = model_houses.coef_

print("\nFeature Importance (coefficients):")
for name, coef in zip(feature_names, coefficients):
    print(f"  {name}: ${coef:,.2f}")
print(f"  Intercept: ${model_houses.intercept_:,.2f}")

# ============================================================================
# 9. MAKING REAL PREDICTIONS
# ============================================================================
print("\n9. Predicting New House Prices")
print("-" * 40)

# New houses to predict
new_houses = np.array([
    [2000, 3, 5],   # 2000 sq ft, 3 bed, 5 years old
    [1500, 2, 15],  # 1500 sq ft, 2 bed, 15 years old
    [2800, 4, 2],   # 2800 sq ft, 4 bed, 2 years old
])

predictions = model_houses.predict(new_houses)

print("Predictions:")
for i, house in enumerate(new_houses):
    print(f"  House {i+1}: {house[0]:.0f} sq ft, {house[1]:.0f} beds, " +
          f"{house[2]:.0f} years → ${predictions[i]:,.0f}")

# Visualize predictions vs actual
plt.figure(figsize=(10, 6))
plt.scatter(y_test, test_pred, alpha=0.6, s=50)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()],
         'r--', linewidth=2, label='Perfect Prediction')
plt.xlabel('Actual Price ($)')
plt.ylabel('Predicted Price ($)')
plt.title(f'House Price Predictions (Test Set R² = {test_r2:.3f})')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('02_supervised_learning/plot3_predictions.png', dpi=100, bbox_inches='tight')
plt.close()
print("\nSaved: plot3_predictions.png")

# ============================================================================
# KEY TAKEAWAYS
# ============================================================================
print("\n\n" + "=" * 60)
print("KEY TAKEAWAYS")
print("=" * 60)
print("""
LINEAR REGRESSION FUNDAMENTALS:

1. Purpose:
   - Predict continuous numerical values
   - Find linear relationship between features and target

2. How it works:
   - Finds best-fit line: y = mx + b (or y = w₁x₁ + w₂x₂ + ... + b)
   - Minimizes prediction errors (squared differences)

3. When to use:
   ✓ Predicting prices, quantities, temperatures
   ✓ Simple baseline model
   ✓ Interpretable results (coefficients show feature importance)

4. Limitations:
   ✗ Only captures linear relationships
   ✗ Sensitive to outliers
   ✗ Assumes features are independent

5. Evaluation Metrics:
   - RMSE: Average prediction error in original units
   - R²: Proportion of variance explained (0 to 1)

6. CRITICAL PRACTICE:
   - Always split data into train/test
   - Never evaluate on training data
   - Check if train/test scores are similar

REAL-WORLD WORKFLOW:
1. Load and explore data
2. Split into train/test
3. Train model on training data
4. Evaluate on test data
5. If performance is good, use for predictions

NEXT: Move to logistic_regression.py for classification!
""")
