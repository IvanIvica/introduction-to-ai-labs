# Introduction to Artificial Intelligence Labs

Selected programming assignments completed as part of the **Introduction to Artificial Intelligence** course at FER, University of Zagreb.

The repository contains implementations of machine learning and artificial intelligence algorithms developed from scratch in Python.

## Labs

### [ID3 Decision Tree](./id3-decision-tree/)

Implementation of the ID3 decision tree learning algorithm for categorical classification.

The solution includes:

- entropy and information gain
- recursive decision tree construction
- prediction on unseen data
- optional maximum tree depth
- accuracy evaluation
- confusion matrix generation

The implementation uses only the Python standard library and does not depend on external machine learning frameworks.

### [Genetic Algorithm Optimized Neural Network](./genetic-neural-network/)

Implementation of a feedforward neural network whose weights and biases are optimized using a generational genetic algorithm instead of backpropagation.

The solution includes:

- feedforward neural networks with configurable architectures
- sigmoid hidden layers and a linear output layer
- mean squared error for regression
- fitness-proportional selection
- elitism
- arithmetic-mean crossover
- Gaussian mutation

The implementation is written in Python and uses NumPy for numerical operations.

## Repository Structure

```text
introduction-to-ai-labs/
│
├── README.md
│
├── id3-decision-tree/
│   ├── assignment.pdf
│   ├── solution.py
│   └── README.md
│
└── genetic-neural-network/
    ├── assignment.pdf
    ├── solution.py
    └── README.md
```

Each lab folder contains:

- `assignment.pdf` - the original assignment specification
- `solution.py` - the Python implementation
- `README.md` - a short description and usage instructions

## Technologies

- Python
- NumPy
- Machine learning algorithms implemented from scratch

## Course

**Introduction to Artificial Intelligence**  
Faculty of Electrical Engineering and Computing (FER)  
University of Zagreb
