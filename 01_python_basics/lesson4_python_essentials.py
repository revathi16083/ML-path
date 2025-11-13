"""
Lesson 4: Python Programming Essentials
========================================
Core Python concepts you need before diving into ML.
If you're already comfortable with Python, this is a quick review.
"""

print("=" * 60)
print("LESSON 4: Python Programming Essentials")
print("=" * 60)

# ============================================================================
# 1. VARIABLES AND DATA TYPES
# ============================================================================
print("\n1. Variables and Data Types")
print("-" * 40)

# Basic types
integer_var = 42
float_var = 3.14
string_var = "Hello, ML!"
boolean_var = True

print(f"Integer: {integer_var} (type: {type(integer_var).__name__})")
print(f"Float: {float_var} (type: {type(float_var).__name__})")
print(f"String: {string_var} (type: {type(string_var).__name__})")
print(f"Boolean: {boolean_var} (type: {type(boolean_var).__name__})")

# ============================================================================
# 2. LISTS (Dynamic Arrays)
# ============================================================================
print("\n\n2. Lists")
print("-" * 40)

# Create and manipulate lists
numbers = [1, 2, 3, 4, 5]
mixed = [1, "two", 3.0, True]  # Can hold different types

print(f"Numbers: {numbers}")
print(f"First element: {numbers[0]}")
print(f"Last element: {numbers[-1]}")
print(f"Slice [1:4]: {numbers[1:4]}")

# List operations
numbers.append(6)           # Add to end
print(f"After append(6): {numbers}")

numbers.insert(0, 0)        # Insert at position
print(f"After insert(0, 0): {numbers}")

numbers.remove(3)           # Remove first occurrence
print(f"After remove(3): {numbers}")

# List comprehension (VERY IMPORTANT in Python/ML)
squares = [x**2 for x in range(5)]
print(f"Squares [0-4]: {squares}")

evens = [x for x in range(10) if x % 2 == 0]
print(f"Even numbers [0-9]: {evens}")

# ============================================================================
# 3. DICTIONARIES (Key-Value Pairs)
# ============================================================================
print("\n\n3. Dictionaries")
print("-" * 40)

# Create dictionary
student = {
    'name': 'Alice',
    'age': 20,
    'major': 'Computer Science',
    'gpa': 3.8
}

print(f"Student: {student}")
print(f"Name: {student['name']}")
print(f"GPA: {student['gpa']}")

# Add/modify entries
student['year'] = 'Junior'
student['gpa'] = 3.9
print(f"\nUpdated student: {student}")

# Iterate through dictionary
print("\nStudent details:")
for key, value in student.items():
    print(f"  {key}: {value}")

# Dictionary comprehension
squared_dict = {x: x**2 for x in range(5)}
print(f"\nSquared dict: {squared_dict}")

# ============================================================================
# 4. CONTROL FLOW
# ============================================================================
print("\n\n4. Control Flow")
print("-" * 40)

# If-elif-else
score = 85
print(f"Score: {score}")

if score >= 90:
    grade = 'A'
elif score >= 80:
    grade = 'B'
elif score >= 70:
    grade = 'C'
else:
    grade = 'F'

print(f"Grade: {grade}")

# For loops
print("\nCounting 1 to 5:")
for i in range(1, 6):
    print(i, end=' ')
print()

print("\nIterating through list:")
fruits = ['apple', 'banana', 'cherry']
for fruit in fruits:
    print(f"  - {fruit}")

# While loop
print("\nCountdown from 5:")
count = 5
while count > 0:
    print(count, end=' ')
    count -= 1
print("Blast off!")

# ============================================================================
# 5. FUNCTIONS
# ============================================================================
print("\n\n5. Functions")
print("-" * 40)

# Basic function
def greet(name):
    """Simple greeting function"""
    return f"Hello, {name}!"

print(greet("Alice"))

# Function with multiple parameters and default values
def calculate_grade(score, extra_credit=0):
    """Calculate grade with optional extra credit"""
    total = score + extra_credit
    if total >= 90:
        return 'A'
    elif total >= 80:
        return 'B'
    elif total >= 70:
        return 'C'
    else:
        return 'F'

print(f"Score 85: {calculate_grade(85)}")
print(f"Score 85 + 10 extra: {calculate_grade(85, 10)}")

# Function returning multiple values
def get_stats(numbers):
    """Return mean and sum of a list"""
    total = sum(numbers)
    mean = total / len(numbers)
    return mean, total

data = [10, 20, 30, 40, 50]
avg, total = get_stats(data)
print(f"\nData: {data}")
print(f"Average: {avg}, Total: {total}")

# Lambda functions (anonymous functions)
square = lambda x: x**2
print(f"\nLambda square(5): {square(5)}")

# Useful with map, filter
numbers = [1, 2, 3, 4, 5]
squared = list(map(lambda x: x**2, numbers))
evens = list(filter(lambda x: x % 2 == 0, numbers))
print(f"Squared: {squared}")
print(f"Evens: {evens}")

# ============================================================================
# 6. CLASSES AND OBJECTS (OOP Basics)
# ============================================================================
print("\n\n6. Classes and Objects")
print("-" * 40)

class Student:
    """A simple Student class"""

    def __init__(self, name, age, major):
        """Constructor - initializes object"""
        self.name = name
        self.age = age
        self.major = major
        self.gpa = 0.0

    def set_gpa(self, gpa):
        """Set GPA"""
        self.gpa = gpa

    def get_info(self):
        """Return student information"""
        return f"{self.name}, {self.age} years old, {self.major} major (GPA: {self.gpa})"

    def is_honor_student(self):
        """Check if student is on honor roll"""
        return self.gpa >= 3.5

# Create objects
alice = Student("Alice", 20, "Computer Science")
alice.set_gpa(3.8)

bob = Student("Bob", 21, "Physics")
bob.set_gpa(3.3)

print(alice.get_info())
print(f"Honor student: {alice.is_honor_student()}")

print(f"\n{bob.get_info()}")
print(f"Honor student: {bob.is_honor_student()}")

# ============================================================================
# 7. FILE HANDLING
# ============================================================================
print("\n\n7. File Handling")
print("-" * 40)

# Write to file
filename = "01_python_basics/sample_data.txt"
with open(filename, 'w') as f:
    f.write("Line 1: Machine Learning\n")
    f.write("Line 2: Deep Learning\n")
    f.write("Line 3: Neural Networks\n")
print(f"Written to {filename}")

# Read from file
with open(filename, 'r') as f:
    content = f.read()
    print(f"\nFile contents:\n{content}")

# Read line by line
print("Reading line by line:")
with open(filename, 'r') as f:
    for i, line in enumerate(f, 1):
        print(f"  Line {i}: {line.strip()}")

# ============================================================================
# 8. EXCEPTION HANDLING
# ============================================================================
print("\n\n8. Exception Handling")
print("-" * 40)

# Try-except for error handling
def divide(a, b):
    """Safe division with error handling"""
    try:
        result = a / b
        return result
    except ZeroDivisionError:
        print("Error: Cannot divide by zero!")
        return None
    except TypeError:
        print("Error: Invalid types for division!")
        return None

print(f"10 / 2 = {divide(10, 2)}")
print(f"10 / 0 = {divide(10, 0)}")
print(f"10 / 'a' = {divide(10, 'a')}")

# ============================================================================
# 9. IMPORTS AND MODULES
# ============================================================================
print("\n\n9. Imports and Modules")
print("-" * 40)

# Different import styles
import math
from math import sqrt, pi
from math import factorial as fact

print(f"math.sqrt(16): {math.sqrt(16)}")
print(f"sqrt(25): {sqrt(25)}")  # Direct import
print(f"pi: {pi}")
print(f"factorial(5): {fact(5)}")  # Aliased import

# ============================================================================
# 10. PRACTICAL EXAMPLE: Simple ML Helper Functions
# ============================================================================
print("\n\n10. Practical Example: ML Helper Functions")
print("-" * 40)

def normalize(data):
    """Normalize data to 0-1 range"""
    min_val = min(data)
    max_val = max(data)
    return [(x - min_val) / (max_val - min_val) for x in data]

def train_test_split(data, train_ratio=0.8):
    """Split data into training and testing sets"""
    split_point = int(len(data) * train_ratio)
    train = data[:split_point]
    test = data[split_point:]
    return train, test

def accuracy(predictions, actual):
    """Calculate prediction accuracy"""
    correct = sum(p == a for p, a in zip(predictions, actual))
    return correct / len(actual)

# Test the functions
data = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
print(f"Original data: {data}")

normalized = normalize(data)
print(f"Normalized: {[f'{x:.2f}' for x in normalized]}")

train, test = train_test_split(data, 0.7)
print(f"\nTrain set (70%): {train}")
print(f"Test set (30%): {test}")

predictions = [1, 0, 1, 1, 0]
actual = [1, 0, 1, 0, 0]
acc = accuracy(predictions, actual)
print(f"\nPredictions: {predictions}")
print(f"Actual:      {actual}")
print(f"Accuracy:    {acc:.2%}")

# ============================================================================
# KEY TAKEAWAYS
# ============================================================================
print("\n\n" + "=" * 60)
print("KEY TAKEAWAYS")
print("=" * 60)
print("""
ESSENTIAL PYTHON FOR ML:

1. Data Structures:
   - Lists: Ordered collections [1, 2, 3]
   - Dictionaries: Key-value pairs {'key': 'value'}
   - List comprehensions: [x**2 for x in range(10)]

2. Control Flow:
   - if/elif/else for conditions
   - for loops for iteration
   - while loops for conditional iteration

3. Functions:
   - Define reusable code blocks
   - Return values
   - Lambda functions for simple operations

4. Classes:
   - Organize code into objects
   - Used heavily in ML frameworks

5. File I/O:
   - Read/write data files
   - Use 'with' statement for safety

6. Exception Handling:
   - try/except for error handling
   - Important for robust ML code

7. Imports:
   - Use external libraries
   - import numpy, pandas, etc.

YOU NOW HAVE THE PYTHON FOUNDATION FOR ML!

NEXT: Complete exercises.py to practice these concepts
""")
