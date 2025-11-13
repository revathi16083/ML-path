# Getting Started with Machine Learning

Welcome! This guide will help you begin your ML journey.

## Step 1: Set Up Your Environment

### Install Python
Make sure you have Python 3.8+ installed:
```bash
python --version
```

### Create Virtual Environment
```bash
# Create virtual environment
python -m venv ml_env

# Activate it
# On Linux/Mac:
source ml_env/bin/activate

# On Windows:
ml_env\Scripts\activate
```

### Install Dependencies
```bash
pip install -r requirements.txt
```

This will install:
- NumPy (numerical computing)
- Pandas (data manipulation)
- Matplotlib (visualization)
- Scikit-learn (ML algorithms)
- PyTorch (deep learning)
- Jupyter (interactive notebooks)

## Step 2: Start Learning

### Phase 1: Python Fundamentals (Week 1-2)
**Goal**: Learn Python basics and essential libraries

Start here: `01_python_basics/`

1. Run `python 01_python_basics/lesson1_numpy.py`
2. Read the output and code comments carefully
3. Experiment by changing values
4. Move through lessons 1-4
5. Complete `exercises.py`

**Time**: 1-2 weeks (1-2 hours/day)

### Phase 2: Supervised Learning (Week 3-6)
**Goal**: Understand fundamental ML algorithms

Start here: `02_supervised_learning/`

1. Read `README.md` for overview
2. Work through `linear_regression.py`
3. Understand train-test split concept
4. Learn evaluation metrics

**Key Concepts**:
- Features vs targets
- Training vs testing
- Overfitting vs underfitting
- Model evaluation

**Time**: 2-4 weeks

### Phase 3: Neural Networks from Scratch (Week 7-10)
**Goal**: Understand how neural networks really work

Start here: `05_neural_networks_scratch/`

1. Study `simple_neural_network.py`
2. Understand forward/backward propagation
3. Learn about activation functions
4. Implement XOR problem

**Why from scratch?**
- Deep understanding of fundamentals
- Better debugging skills
- Appreciate modern frameworks

**Time**: 2-3 weeks

### Phase 4: Deep Learning with PyTorch (Week 11-16)
**Goal**: Build modern deep learning models

Start here: `06_deep_learning_pytorch/`

1. Learn PyTorch basics
2. Build image classifiers
3. Use pre-trained models
4. Work on real projects

**Time**: 3-4 weeks

## Step 3: Practice Projects

After completing the tutorials, build projects in `09_projects/`:
- House price prediction
- Image classification
- Sentiment analysis
- Your own ideas!

## Learning Tips

### 1. Don't Rush
Understanding > Speed. Take time to really grasp concepts.

### 2. Code Along
Don't just read - type the code yourself. Experiment!

### 3. Understand Errors
Error messages are learning opportunities. Read them carefully.

### 4. Visualize Everything
Use matplotlib to visualize data, results, training progress.

### 5. Practice Daily
Consistency matters more than intensity. 1 hour daily > 7 hours once a week.

### 6. Build Projects
Apply what you learn. Nothing beats hands-on experience.

### 7. Use Resources
- Documentation: NumPy, Pandas, PyTorch docs
- Community: Stack Overflow, Reddit r/MachineLearning
- Papers: arxiv.org for latest research

## Common Pitfalls

### ❌ Skipping Fundamentals
Don't jump straight to deep learning. Build a solid foundation first.

### ❌ Not Understanding the Math
You don't need to be a mathematician, but understand basic concepts:
- What is a gradient?
- Why do we use loss functions?
- What does backpropagation do?

### ❌ Only Watching Tutorials
Passive learning doesn't work. Code along and experiment!

### ❌ Ignoring Data Preparation
80% of ML is data cleaning and preparation. Don't skip this!

### ❌ Not Testing Properly
Always use separate test data. Never evaluate on training data!

## Recommended Study Schedule

### Beginner (4 months)
- **Weeks 1-2**: Python basics
- **Weeks 3-6**: Supervised learning
- **Weeks 7-10**: Neural networks from scratch
- **Weeks 11-16**: PyTorch and projects

### Time Commitment
- **Minimum**: 1 hour/day, 5 days/week
- **Recommended**: 2 hours/day, 6 days/week
- **Intensive**: 4+ hours/day

## What to Do When Stuck

1. **Read error messages carefully**
   - They tell you exactly what's wrong

2. **Print intermediate values**
   - Use print() liberally to understand data flow

3. **Check shapes**
   - Most errors are shape mismatches
   - Print tensor/array shapes often

4. **Simplify**
   - Test with smaller data
   - Use simpler models first

5. **Search online**
   - Stack Overflow, GitHub issues
   - PyTorch forums

6. **Review previous lessons**
   - Often the answer is in earlier material

## Tools You'll Use

### Jupyter Notebooks
Great for exploration and learning:
```bash
jupyter notebook
```

### VS Code
Excellent Python IDE with ML extensions

### Google Colab
Free GPU access for deep learning:
- Go to colab.research.google.com
- Upload your .py files as notebooks
- Runtime → Change runtime type → GPU

## Next Steps After This Course

### 1. Specialize
Choose an area:
- Computer Vision (images, video)
- Natural Language Processing (text)
- Reinforcement Learning (agents, games)
- Time Series (forecasting)

### 2. Online Courses
- Andrew Ng's ML course (Coursera)
- Fast.ai Practical Deep Learning
- Stanford CS231n (Computer Vision)

### 3. Kaggle Competitions
- Real-world datasets
- Learn from others' solutions
- Build portfolio

### 4. Research Papers
- Read 1-2 papers per week
- Implement interesting ideas
- Stay current with field

### 5. Build Portfolio
- GitHub projects
- Blog posts explaining concepts
- Kaggle notebooks
- Contribute to open source

## Resources

### Documentation
- NumPy: https://numpy.org/doc/
- Pandas: https://pandas.pydata.org/docs/
- PyTorch: https://pytorch.org/docs/
- Scikit-learn: https://scikit-learn.org/stable/

### Tutorials
- PyTorch tutorials: pytorch.org/tutorials
- Fast.ai: course.fast.ai
- Google ML Crash Course: developers.google.com/machine-learning/crash-course

### Communities
- r/MachineLearning (Reddit)
- r/learnmachinelearning (Reddit)
- PyTorch Forums: discuss.pytorch.org
- Stack Overflow

### Books
- "Deep Learning" by Goodfellow et al. (free online)
- "Hands-On Machine Learning" by Aurélien Géron
- "Pattern Recognition and Machine Learning" by Bishop

## Troubleshooting

### Import Errors
```bash
# Make sure virtual environment is activated
source ml_env/bin/activate  # or ml_env\Scripts\activate on Windows

# Reinstall packages
pip install -r requirements.txt
```

### GPU Not Detected
```bash
# Check CUDA
python -c "import torch; print(torch.cuda.is_available())"

# Reinstall PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Out of Memory (GPU)
- Reduce batch size
- Use smaller model
- Clear GPU cache: `torch.cuda.empty_cache()`

## Quick Reference

### Common Commands
```bash
# Run a lesson
python 01_python_basics/lesson1_numpy.py

# Start Jupyter
jupyter notebook

# Check installed packages
pip list

# Update a package
pip install --upgrade numpy
```

### Common Patterns
```python
# Load data
import pandas as pd
df = pd.read_csv('data.csv')

# Train-test split
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model.fit(X_train, y_train)

# Evaluate
from sklearn.metrics import accuracy_score
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
```

## Ready to Start?

1. ✅ Installed Python and dependencies
2. ✅ Activated virtual environment
3. ✅ Read this guide
4. ➡️ **Start with `01_python_basics/lesson1_numpy.py`**

Remember: Everyone starts as a beginner. Be patient with yourself, stay curious, and enjoy the journey!

Happy learning! 🚀
