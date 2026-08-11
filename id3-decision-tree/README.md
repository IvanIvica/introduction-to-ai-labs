# ID3 Decision Tree

Implementation of the ID3 decision tree algorithm for the Introduction to Artificial Intelligence course at FER, University of Zagreb.

This folder contains:

- [assignment.pdf](assignment.pdf) — the original assignment specification
- [solution.py](solution.py) — the Python implementation of the ID3 decision tree
- [README.md](README.md) — this overview and usage guide

## What the program does

The implementation loads a training CSV file and a test CSV file, builds an ID3 decision tree from scratch, and prints:

- the learned decision tree branches
- predictions for the test set
- classification accuracy
- a confusion matrix

It also supports an optional maximum tree depth and uses alphabetical tie-breaking when multiple features have the same information gain.

## How to run

Run the script from this folder with a training file and a test file:

```bash
python solution.py train.csv test.csv
```

To limit the maximum depth of the tree, pass a third argument:

```bash
python solution.py train.csv test.csv 2
```

A maximum depth of `0` makes the root node a leaf and uses the majority class from the training set for prediction.

The script expects CSV files with:

- a header row
- the class label in the last column
- the same feature names used in both the training and test files

## Output format

The program prints the following sections:

- `[BRANCHES]` — all root-to-leaf decision paths
- `[PREDICTIONS]` — predicted labels for the test set
- `[ACCURACY]` — accuracy score for the predictions
- `[CONFUSION_MATRIX]` — confusion matrix for the evaluated test examples

## Notes

The implementation uses only the Python standard library and does not depend on external machine learning packages.