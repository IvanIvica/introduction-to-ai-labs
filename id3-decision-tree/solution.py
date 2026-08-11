import sys
import math
import csv
from collections import Counter, defaultdict

class ID3Node:
    def __init__(self, depth=0):
        self.feature = None
        self.children = dict() #  mapping feature values to child nodes
        self.label = None
        self.depth = depth
        self.majority_label = None # the most common label in the node's data, used as fallback during prediction

class ID3:
    def __init__(self, max_depth=None):
        self.max_depth = max_depth
        self.root = None
        self.feature_names = []
        self.label_index = -1

    def fit(self, data, feature_names):
        self.feature_names = feature_names[:-1]  # Exclude class label
        self.label_index = len(feature_names) - 1
        self.root = self._build_tree(data, self.feature_names, depth=1) # starts building the tree from depth 1

    def _entropy(self, data):
        labels = [row[self.label_index] for row in data]
        total = len(labels)
        counts = Counter(labels)
        return -sum((count/total) * math.log2(count/total) for count in counts.values())

    def _info_gain(self, data, feature):
        index = self.feature_names.index(feature)
        total = len(data)
        original_entropy = self._entropy(data)

        subsets = defaultdict(list)
        for row in data:
            subsets[row[index]].append(row)

        weighted_entropy = sum((len(subset)/total) * self._entropy(subset)
                               for subset in subsets.values())
        return original_entropy - weighted_entropy

    def _majority_label(self, data):
        labels = [row[self.label_index] for row in data]
        counter = Counter(labels)
        max_freq = max(counter.values())
        return sorted([k for k, v in counter.items() if v == max_freq])[0]
        # returns the most frequent label (lexical tie-break)

    def _build_tree(self, data, features, depth):
        node = ID3Node(depth)
        node.majority_label = self._majority_label(data) # fallback predictions
        #Base Case
        labels = [row[self.label_index] for row in data]
        if labels.count(labels[0]) == len(labels):
            node.label = labels[0]
            return node
        # if labels are the same it's a leaf
        if not features or (self.max_depth is not None and depth > self.max_depth):
            node.label = node.majority_label
            return node
        # stop if max depth reached or no more features: make it a leaf with majority label

        gains = [(f, self._info_gain(data, f)) for f in features]
        gains.sort(key=lambda x: (-x[1], x[0]))  # Sort by gain desc, name asc
        best_feature = gains[0][0]
        # choose feature with highest information gain (tie-break by name)

        node.feature = best_feature
        index = self.feature_names.index(best_feature)
        feature_values = set(row[index] for row in data)
        # split on best feature and recurse for each value
        
        for value in sorted(feature_values):
            subset = [row for row in data if row[index] == value]
            if not subset:
                leaf = ID3Node(depth+1)
                leaf.label = self._majority_label(data)
                leaf.majority_label = leaf.label
                node.children[value] = leaf
            else:
                remaining_features = [f for f in features if f != best_feature]
                node.children[value] = self._build_tree(subset, remaining_features, depth+1)
        return node
        # handle each feature value by creating child nodes

    def predict(self, data):
        predictions = []
        for row in data:
            predictions.append(self._predict_row(row))
        return predictions
    # predict labels for each row in the test set

    def _predict_row(self, row):
        node = self.root
        while node.label is None:
            index = self.feature_names.index(node.feature)
            value = row[index]
            if value in node.children:
                node = node.children[value]
            else:
                return node.majority_label  # Handle unseen feature values
        return node.label
    # traverse the tree using feature values until a leaf is reached

    def print_branches(self):
        print("[BRANCHES]:")
        self._print_node(self.root, path=[])

    def _print_node(self, node, path):
        if node.label is not None:
            if path:
                print(" ".join(path), node.label)
            else:
                print(node.label)
            return
        for value, child in node.children.items():
            desc = f"{node.depth}:{node.feature}={value}"
            self._print_node(child, path + [desc])
    # recursively print decision path to each leaf

def load_csv(path):
    with open(path, encoding='utf-8') as f:
        reader = csv.reader(f)
        header = next(reader)
        data = [row for row in reader]
    return data, header

def calculate_accuracy(true_labels, predictions):
    correct = sum(1 for t, p in zip(true_labels, predictions) if t == p)
    return round(correct / len(true_labels), 5)

def print_confusion_matrix(true_labels, predictions):
    print("[CONFUSION_MATRIX]:")
    labels = sorted(set(true_labels) | set(predictions))
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0]*len(labels) for _ in labels]
    for t, p in zip(true_labels, predictions):
        matrix[index[t]][index[p]] += 1
    for row in matrix:
        print(" ".join(str(x) for x in row))
 
def main():
    train_path = sys.argv[1]
    test_path = sys.argv[2]
    max_depth = int(sys.argv[3]) if len(sys.argv) > 3 else None

    train_data, train_header = load_csv(train_path)
    test_data, test_header = load_csv(test_path)

    model = ID3(max_depth)
    model.fit(train_data, train_header)

    model.print_branches()
    predictions = model.predict(test_data)
    print("[PREDICTIONS]:", " ".join(predictions))

    true_labels = [row[-1] for row in test_data]
    print(f"[ACCURACY]: {calculate_accuracy(true_labels, predictions):.5f}")
    print_confusion_matrix(true_labels, predictions)

if __name__ == '__main__':
    main()