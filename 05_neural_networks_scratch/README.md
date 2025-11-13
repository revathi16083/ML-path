# Phase 3: Neural Networks from Scratch

## What is a Neural Network?

A neural network is inspired by the human brain. It consists of layers of interconnected "neurons" that process information and learn patterns.

## Why Build from Scratch?

Understanding the internals helps you:
- Grasp how deep learning really works
- Debug issues more effectively
- Make better architectural choices
- Appreciate frameworks like PyTorch

## Architecture

```
Input Layer → Hidden Layer(s) → Output Layer
     ↓              ↓                ↓
  Features    Pattern Detection   Predictions
```

## Key Components

1. **Neurons**: Basic computational units
2. **Weights**: Learned parameters
3. **Biases**: Shift activation functions
4. **Activation Functions**: Add non-linearity
5. **Forward Pass**: Compute predictions
6. **Loss Function**: Measure errors
7. **Backpropagation**: Update weights to reduce errors
8. **Gradient Descent**: Optimization algorithm

## Lessons

1. **perceptron.py** - Single neuron, simplest neural unit
2. **simple_neural_network.py** - Complete network from scratch
3. **activation_functions.py** - ReLU, Sigmoid, Tanh explained
4. **backpropagation_explained.py** - The learning algorithm
5. **mnist_from_scratch.py** - Recognize handwritten digits

## Prerequisites

- Phase 1 (Python Basics)
- Phase 2 (Supervised Learning)
- Basic calculus concepts (derivatives)
- Linear algebra basics (matrices, dot product)

## Time Estimate

2-3 weeks if dedicating 1-2 hours per day
