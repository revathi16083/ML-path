"""
Lesson 2: Pandas for Data Manipulation
=======================================
Pandas is like Excel for Python. It's essential for loading, cleaning,
and exploring datasets before feeding them to ML models.
"""

import pandas as pd
import numpy as np

print("=" * 60)
print("LESSON 2: Pandas Fundamentals")
print("=" * 60)

# ============================================================================
# 1. CREATING DATAFRAMES
# ============================================================================
print("\n1. Creating DataFrames")
print("-" * 40)

# DataFrame from dictionary
data = {
    'Name': ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve'],
    'Age': [25, 30, 35, 28, 32],
    'Salary': [50000, 60000, 75000, 55000, 70000],
    'Department': ['HR', 'IT', 'IT', 'HR', 'Finance']
}

df = pd.DataFrame(data)
print("Employee DataFrame:")
print(df)
print(f"\nShape: {df.shape}")  # (5 rows, 4 columns)

# ============================================================================
# 2. VIEWING DATA
# ============================================================================
print("\n\n2. Viewing Data")
print("-" * 40)

# First few rows
print("First 3 rows:")
print(df.head(3))

# Column names and types
print("\n\nColumn information:")
print(df.info())

# Summary statistics
print("\n\nSummary statistics:")
print(df.describe())

# ============================================================================
# 3. SELECTING DATA
# ============================================================================
print("\n\n3. Selecting Data")
print("-" * 40)

# Select single column (returns Series)
print("Ages:")
print(df['Age'])

# Select multiple columns
print("\n\nNames and Salaries:")
print(df[['Name', 'Salary']])

# Select rows by index
print("\n\nFirst 2 rows:")
print(df.iloc[0:2])  # iloc = integer location

# Select by condition
print("\n\nEmployees older than 28:")
print(df[df['Age'] > 28])

print("\n\nIT Department employees:")
print(df[df['Department'] == 'IT'])

# Multiple conditions
print("\n\nIT employees with salary > 65000:")
print(df[(df['Department'] == 'IT') & (df['Salary'] > 65000)])

# ============================================================================
# 4. ADDING AND MODIFYING DATA
# ============================================================================
print("\n\n4. Adding and Modifying Data")
print("-" * 40)

# Add new column
df['Bonus'] = df['Salary'] * 0.1  # 10% bonus
print("DataFrame with Bonus column:")
print(df)

# Modify existing column
df['Age'] = df['Age'] + 1  # Everyone gets a year older
print("\n\nAfter birthday:")
print(df[['Name', 'Age']])

# ============================================================================
# 5. GROUPING AND AGGREGATION
# ============================================================================
print("\n\n5. Grouping and Aggregation")
print("-" * 40)

# Group by department and calculate average salary
print("Average salary by department:")
print(df.groupby('Department')['Salary'].mean())

# Multiple aggregations
print("\n\nDepartment statistics:")
print(df.groupby('Department').agg({
    'Salary': ['mean', 'min', 'max'],
    'Age': 'mean'
}))

# ============================================================================
# 6. HANDLING MISSING DATA
# ============================================================================
print("\n\n6. Handling Missing Data")
print("-" * 40)

# Create DataFrame with missing values
data_with_missing = {
    'A': [1, 2, np.nan, 4, 5],
    'B': [10, np.nan, 30, 40, 50],
    'C': [100, 200, 300, 400, 500]
}
df_missing = pd.DataFrame(data_with_missing)

print("DataFrame with missing values (NaN):")
print(df_missing)

# Check for missing values
print("\n\nMissing values per column:")
print(df_missing.isnull().sum())

# Drop rows with missing values
print("\n\nAfter dropping rows with NaN:")
print(df_missing.dropna())

# Fill missing values
print("\n\nAfter filling NaN with 0:")
print(df_missing.fillna(0))

# Fill with mean (common in ML!)
print("\n\nAfter filling NaN with column mean:")
print(df_missing.fillna(df_missing.mean()))

# ============================================================================
# 7. READING AND WRITING FILES
# ============================================================================
print("\n\n7. Reading and Writing Files")
print("-" * 40)

# Save to CSV
df.to_csv('employees.csv', index=False)
print("Saved to employees.csv")

# Read from CSV
df_loaded = pd.read_csv('employees.csv')
print("\nLoaded from CSV:")
print(df_loaded)

# Common file operations:
# df.to_csv('file.csv')      # Write CSV
# df.read_csv('file.csv')    # Read CSV
# df.to_excel('file.xlsx')   # Write Excel
# df.read_excel('file.xlsx') # Read Excel
# df.to_json('file.json')    # Write JSON

# ============================================================================
# 8. PRACTICAL EXAMPLE: Data Exploration
# ============================================================================
print("\n\n8. Practical Example: Exploring a Dataset")
print("-" * 40)

# Create a sample student grades dataset
np.random.seed(42)  # For reproducibility
students_data = {
    'Student_ID': range(1, 51),
    'Math': np.random.randint(60, 100, 50),
    'Science': np.random.randint(55, 100, 50),
    'English': np.random.randint(65, 100, 50)
}
grades = pd.DataFrame(students_data)

# Add total and average
grades['Total'] = grades[['Math', 'Science', 'English']].sum(axis=1)
grades['Average'] = grades[['Math', 'Science', 'English']].mean(axis=1)

print("Student Grades (first 10):")
print(grades.head(10))

print("\n\nOverall Statistics:")
print(grades[['Math', 'Science', 'English']].describe())

print("\n\nTop 5 students by average:")
print(grades.nlargest(5, 'Average')[['Student_ID', 'Math', 'Science', 'English', 'Average']])

print("\n\nStudents who failed any subject (< 60):")
failing = grades[(grades['Math'] < 60) | (grades['Science'] < 60) | (grades['English'] < 60)]
print(f"Number of students: {len(failing)}")
if len(failing) > 0:
    print(failing[['Student_ID', 'Math', 'Science', 'English']])

print("\n\nCorrelation between subjects:")
print(grades[['Math', 'Science', 'English']].corr())

# ============================================================================
# KEY TAKEAWAYS
# ============================================================================
print("\n\n" + "=" * 60)
print("KEY TAKEAWAYS")
print("=" * 60)
print("""
1. DataFrames are tables with rows and columns
2. Use df[column] to select columns, df[condition] to filter rows
3. groupby() is powerful for aggregating data
4. Handle missing data with dropna() or fillna()
5. Easy to read/write CSV, Excel, JSON files
6. describe() gives quick statistical overview
7. Always explore your data before training ML models!

REAL ML WORKFLOW:
1. Load data (read_csv)
2. Explore (head, describe, info)
3. Clean (handle missing values, outliers)
4. Transform (create features, normalize)
5. Split into train/test sets
6. Feed to ML model

NEXT: Run this file, then move to lesson3_matplotlib.py
""")

# Clean up
import os
if os.path.exists('employees.csv'):
    os.remove('employees.csv')
    print("\nCleaned up employees.csv file")
