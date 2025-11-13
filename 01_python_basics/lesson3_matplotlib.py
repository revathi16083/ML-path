"""
Lesson 3: Matplotlib for Data Visualization
============================================
Visualization is crucial for understanding data and ML model performance.
Matplotlib is the foundational plotting library in Python.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

print("=" * 60)
print("LESSON 3: Matplotlib for Visualization")
print("=" * 60)
print("\nNote: Plots will be saved as PNG files in this directory")
print("You can also display them interactively by uncommenting plt.show()")
print("=" * 60)

# ============================================================================
# 1. BASIC LINE PLOT
# ============================================================================
print("\n1. Creating Basic Line Plot")
print("-" * 40)

# Create data
x = np.linspace(0, 10, 100)  # 100 points from 0 to 10
y = np.sin(x)

# Create plot
plt.figure(figsize=(10, 6))
plt.plot(x, y, color='blue', linewidth=2, label='sin(x)')
plt.plot(x, np.cos(x), color='red', linewidth=2, label='cos(x)')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Sine and Cosine Functions')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('01_python_basics/plot1_line.png', dpi=100, bbox_inches='tight')
plt.close()
print("Saved: plot1_line.png")

# ============================================================================
# 2. SCATTER PLOT
# ============================================================================
print("\n2. Creating Scatter Plot")
print("-" * 40)

# Generate random data
np.random.seed(42)
x = np.random.randn(100)
y = 2 * x + np.random.randn(100) * 0.5  # y = 2x + noise

plt.figure(figsize=(10, 6))
plt.scatter(x, y, alpha=0.6, color='green', edgecolors='black')
plt.xlabel('X values')
plt.ylabel('Y values')
plt.title('Scatter Plot: Linear Relationship with Noise')
plt.grid(True, alpha=0.3)
plt.savefig('01_python_basics/plot2_scatter.png', dpi=100, bbox_inches='tight')
plt.close()
print("Saved: plot2_scatter.png")

# ============================================================================
# 3. BAR CHART
# ============================================================================
print("\n3. Creating Bar Chart")
print("-" * 40)

# Sample data: Programming language popularity
languages = ['Python', 'JavaScript', 'Java', 'C++', 'Go']
popularity = [85, 75, 70, 60, 55]

plt.figure(figsize=(10, 6))
bars = plt.bar(languages, popularity, color=['#3776ab', '#f7df1e', '#007396', '#00599c', '#00add8'])
plt.xlabel('Programming Language')
plt.ylabel('Popularity Score')
plt.title('Programming Language Popularity')
plt.ylim(0, 100)

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
            f'{height}',
            ha='center', va='bottom')

plt.savefig('01_python_basics/plot3_bar.png', dpi=100, bbox_inches='tight')
plt.close()
print("Saved: plot3_bar.png")

# ============================================================================
# 4. HISTOGRAM
# ============================================================================
print("\n4. Creating Histogram")
print("-" * 40)

# Generate data: test scores (normal distribution)
np.random.seed(42)
scores = np.random.normal(75, 10, 1000)  # mean=75, std=10, 1000 samples

plt.figure(figsize=(10, 6))
plt.hist(scores, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
plt.xlabel('Test Score')
plt.ylabel('Frequency')
plt.title('Distribution of Test Scores')
plt.axvline(scores.mean(), color='red', linestyle='--', linewidth=2, label=f'Mean = {scores.mean():.1f}')
plt.legend()
plt.grid(True, alpha=0.3, axis='y')
plt.savefig('01_python_basics/plot4_histogram.png', dpi=100, bbox_inches='tight')
plt.close()
print("Saved: plot4_histogram.png")

# ============================================================================
# 5. MULTIPLE SUBPLOTS
# ============================================================================
print("\n5. Creating Multiple Subplots")
print("-" * 40)

# Create 2x2 grid of plots
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Multiple Subplots Example', fontsize=16)

# Plot 1: Line
x = np.linspace(0, 10, 100)
axes[0, 0].plot(x, x**2)
axes[0, 0].set_title('Quadratic Function')
axes[0, 0].set_xlabel('x')
axes[0, 0].set_ylabel('x²')
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Scatter
x_scatter = np.random.randn(50)
y_scatter = np.random.randn(50)
axes[0, 1].scatter(x_scatter, y_scatter, alpha=0.6)
axes[0, 1].set_title('Random Scatter')
axes[0, 1].set_xlabel('X')
axes[0, 1].set_ylabel('Y')
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Bar
categories = ['A', 'B', 'C', 'D']
values = [23, 45, 56, 78]
axes[1, 0].bar(categories, values, color='coral')
axes[1, 0].set_title('Category Values')
axes[1, 0].set_xlabel('Category')
axes[1, 0].set_ylabel('Value')

# Plot 4: Histogram
data = np.random.exponential(2, 1000)
axes[1, 1].hist(data, bins=30, color='lightgreen', edgecolor='black')
axes[1, 1].set_title('Exponential Distribution')
axes[1, 1].set_xlabel('Value')
axes[1, 1].set_ylabel('Frequency')

plt.tight_layout()
plt.savefig('01_python_basics/plot5_subplots.png', dpi=100, bbox_inches='tight')
plt.close()
print("Saved: plot5_subplots.png")

# ============================================================================
# 6. ML-RELEVANT: LOSS CURVES
# ============================================================================
print("\n6. ML Example: Training Loss Curve")
print("-" * 40)

# Simulate training loss over epochs
epochs = np.arange(1, 51)
train_loss = 2.5 * np.exp(-epochs/10) + 0.1 + np.random.randn(50) * 0.05
val_loss = 2.5 * np.exp(-epochs/10) + 0.15 + np.random.randn(50) * 0.08

plt.figure(figsize=(10, 6))
plt.plot(epochs, train_loss, label='Training Loss', linewidth=2)
plt.plot(epochs, val_loss, label='Validation Loss', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Model Training Progress')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('01_python_basics/plot6_loss_curve.png', dpi=100, bbox_inches='tight')
plt.close()
print("Saved: plot6_loss_curve.png")
print("\nThis type of plot is CRUCIAL in ML to monitor model training!")

# ============================================================================
# 7. ML-RELEVANT: CONFUSION MATRIX HEATMAP
# ============================================================================
print("\n7. ML Example: Confusion Matrix")
print("-" * 40)

# Sample confusion matrix for a 3-class classification
confusion_matrix = np.array([
    [45, 3, 2],   # True class 0
    [2, 38, 5],   # True class 1
    [1, 4, 50]    # True class 2
])

plt.figure(figsize=(8, 6))
plt.imshow(confusion_matrix, cmap='Blues', interpolation='nearest')
plt.colorbar()
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.xticks([0, 1, 2], ['Class 0', 'Class 1', 'Class 2'])
plt.yticks([0, 1, 2], ['Class 0', 'Class 1', 'Class 2'])

# Add text annotations
for i in range(3):
    for j in range(3):
        plt.text(j, i, str(confusion_matrix[i, j]),
                ha='center', va='center',
                color='white' if confusion_matrix[i, j] > 25 else 'black',
                fontsize=16, fontweight='bold')

plt.savefig('01_python_basics/plot7_confusion_matrix.png', dpi=100, bbox_inches='tight')
plt.close()
print("Saved: plot7_confusion_matrix.png")
print("Confusion matrices show classification accuracy per class")

# ============================================================================
# 8. PRACTICAL EXAMPLE: DATA EXPLORATION
# ============================================================================
print("\n8. Practical Example: Exploring Dataset Relationships")
print("-" * 40)

# Create sample dataset
np.random.seed(42)
n_samples = 200
data = {
    'Hours_Studied': np.random.uniform(1, 10, n_samples),
    'Sleep_Hours': np.random.uniform(4, 9, n_samples),
    'Exercise_Hours': np.random.uniform(0, 3, n_samples)
}
# Test score depends on these factors
data['Test_Score'] = (
    10 * data['Hours_Studied'] +
    5 * data['Sleep_Hours'] +
    3 * data['Exercise_Hours'] +
    np.random.randn(n_samples) * 5
)

df = pd.DataFrame(data)

# Create comprehensive visualization
fig, axes = plt.subplots(2, 2, figsize=(14, 12))
fig.suptitle('Student Performance Analysis', fontsize=16, fontweight='bold')

# Plot 1: Study hours vs Test score
axes[0, 0].scatter(df['Hours_Studied'], df['Test_Score'], alpha=0.5, color='blue')
axes[0, 0].set_xlabel('Hours Studied')
axes[0, 0].set_ylabel('Test Score')
axes[0, 0].set_title('Study Time vs Performance')
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Sleep hours vs Test score
axes[0, 1].scatter(df['Sleep_Hours'], df['Test_Score'], alpha=0.5, color='green')
axes[0, 1].set_xlabel('Sleep Hours')
axes[0, 1].set_ylabel('Test Score')
axes[0, 1].set_title('Sleep vs Performance')
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Distribution of test scores
axes[1, 0].hist(df['Test_Score'], bins=30, color='coral', edgecolor='black', alpha=0.7)
axes[1, 0].set_xlabel('Test Score')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].set_title('Score Distribution')
axes[1, 0].axvline(df['Test_Score'].mean(), color='red', linestyle='--',
                   linewidth=2, label=f'Mean = {df["Test_Score"].mean():.1f}')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3, axis='y')

# Plot 4: Correlation heatmap
correlation = df.corr()
im = axes[1, 1].imshow(correlation, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
axes[1, 1].set_xticks(range(len(correlation.columns)))
axes[1, 1].set_yticks(range(len(correlation.columns)))
axes[1, 1].set_xticklabels(correlation.columns, rotation=45, ha='right')
axes[1, 1].set_yticklabels(correlation.columns)
axes[1, 1].set_title('Feature Correlations')

# Add correlation values
for i in range(len(correlation)):
    for j in range(len(correlation)):
        text = axes[1, 1].text(j, i, f'{correlation.iloc[i, j]:.2f}',
                              ha='center', va='center', color='black', fontsize=9)

plt.colorbar(im, ax=axes[1, 1])
plt.tight_layout()
plt.savefig('01_python_basics/plot8_data_exploration.png', dpi=100, bbox_inches='tight')
plt.close()
print("Saved: plot8_data_exploration.png")
print("This type of analysis helps understand data before ML modeling!")

# ============================================================================
# KEY TAKEAWAYS
# ============================================================================
print("\n\n" + "=" * 60)
print("KEY TAKEAWAYS")
print("=" * 60)
print("""
1. plt.plot() - Line plots for trends
2. plt.scatter() - Scatter plots for relationships
3. plt.bar() - Bar charts for categorical comparisons
4. plt.hist() - Histograms for distributions
5. plt.subplots() - Multiple plots in one figure
6. Always label axes and add titles
7. Use grid() for better readability

ML-SPECIFIC VISUALIZATIONS:
- Loss curves: Monitor training progress
- Confusion matrices: Evaluate classification
- Feature correlations: Understand relationships
- Distribution plots: Check data normality

WHY VISUALIZATION MATTERS IN ML:
- Understand your data before modeling
- Detect outliers and anomalies
- Verify assumptions
- Monitor training progress
- Communicate results

NEXT: Move to lesson4_python_essentials.py for Python fundamentals
""")
