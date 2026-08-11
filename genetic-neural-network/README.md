# Genetic Algorithm Optimized Neural Network

Implementation of a feedforward neural network trained with a generational genetic algorithm for the Introduction to Artificial Intelligence course at FER, University of Zagreb.

This folder contains:

- [assignment.pdf](assignment.pdf) - the original assignment specification
- [solution.py](solution.py) - the Python implementation of the neural network and genetic algorithm
- [README.md](README.md) - this overview and usage guide

## What the program does

The implementation loads training and test datasets, constructs a feedforward neural network, and uses a genetic algorithm to optimize its weights for a regression task. It prints:

- the best training mean squared error every 2000 generations
- the final mean squared error on the test set

Each chromosome represents all network weights and biases. The genetic algorithm uses fitness-proportional selection, arithmetic-mean crossover, elitism, and Gaussian mutation.

The following neural network architectures are supported:

- `5s` - one hidden layer with 5 sigmoid units
- `20s` - one hidden layer with 20 sigmoid units
- `5s5s` - two hidden layers with 5 sigmoid units each

The output layer is linear and always has one unit.

## Requirements

The implementation requires Python and NumPy:

```bash
pip install numpy
```

## How to run

Run the script from this folder with all required command-line arguments:

```bash
python solution.py --train sine_train.txt --test sine_test.txt --nn 5s --popsize 10 --elitism 1 --p 0.1 --K 0.1 --iter 10000
```

The arguments are:

- `--train` - path to the training dataset
- `--test` - path to the test dataset
- `--nn` - network architecture: `5s`, `20s`, or `5s5s`
- `--popsize` - number of chromosomes in the population
- `--elitism` - number of the best chromosomes preserved in each generation
- `--p` - probability of mutating each chromosome weight
- `--K` - standard deviation of the Gaussian mutation noise
- `--iter` - number of genetic algorithm generations

The script expects CSV files with:

- a header row
- real-valued input features
- one real-valued target in the last column

## Output format

Every 2000 generations, the program prints the training error of the best network. After the final generation, it prints the test error:

```text
[Train error @2000]: 0.002901
[Train error @4000]: 0.002151
[Train error @6000]: 0.001792
[Train error @8000]: 0.001636
[Train error @10000]: 0.001443
[Test error]: 0.000922
```

Because the population initialization, selection, and mutation are random, results can differ between runs.

## Notes

The implementation uses NumPy for numerical operations and random sampling. Neural network weights and biases are initialized from a normal distribution with a standard deviation of `0.01`.
