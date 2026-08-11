import numpy as np
import argparse

class NeuralNetwork:
    def __init__(self, architecture, input_dim):
        self.architecture = architecture
        self.input_dim = input_dim
        self.output_dim = 1  # Always 1 for this assignment
        self.weights = self._initialize_weights()

    def _initialize_weights(self):
        weights = []
        layer_dims = [self.input_dim]

        if self.architecture == '5s':
            layer_dims += [5, self.output_dim]
        elif self.architecture == '20s':
            layer_dims += [20, self.output_dim]
        elif self.architecture == '5s5s':
            layer_dims += [5, 5, self.output_dim]
        else:
            raise ValueError("Unsupported architecture")

        for i in range(len(layer_dims) - 1):
            W = np.random.normal(0, 0.01, (layer_dims[i], layer_dims[i+1]))
            b = np.random.normal(0, 0.01, (1, layer_dims[i+1]))
            weights.append((W, b))
        return weights

    def forward(self, X):
        out = X
        for i, (W, b) in enumerate(self.weights):
            out = np.dot(out, W) + b
            if i < len(self.weights) - 1:  # Apply sigmoid except for final layer
                out = 1 / (1 + np.exp(-out))
        return out

    def get_weights_flat(self):
        return np.concatenate([w.flatten() for layer in self.weights for w in layer])

    def set_weights_flat(self, flat_weights):
        new_weights = []
        idx = 0
        layer_dims = [self.input_dim]

        if self.architecture == '5s':
            layer_dims += [5, self.output_dim]
        elif self.architecture == '20s':
            layer_dims += [20, self.output_dim]
        elif self.architecture == '5s5s':
            layer_dims += [5, 5, self.output_dim]

        for i in range(len(layer_dims) - 1):
            in_dim, out_dim = layer_dims[i], layer_dims[i+1]
            size_W = in_dim * out_dim
            size_b = out_dim
            W = flat_weights[idx:idx + size_W].reshape(in_dim, out_dim)
            idx += size_W
            b = flat_weights[idx:idx + size_b].reshape(1, out_dim)
            idx += size_b
            new_weights.append((W, b))
        self.weights = new_weights

    def compute_mse(self, X, Y):
        Y_pred = self.forward(X)
        return np.mean((Y - Y_pred) ** 2)

def load_csv_dataset(path):
    data = np.genfromtxt(path, delimiter=',', skip_header=1)
    X = data[:, :-1]
    y = data[:, -1].reshape(-1, 1)
    return X, y

class GeneticAlgorithm:
    def __init__(self, net_arch, input_dim, pop_size, elitism, mutation_p, mutation_K, n_iter, X_train, y_train):
        self.pop_size = pop_size
        self.elitism = elitism
        self.p = mutation_p
        self.K = mutation_K
        self.n_iter = n_iter
        self.X_train = X_train
        self.y_train = y_train
        self.net_arch = net_arch
        self.input_dim = input_dim

        # Initialize population
        dummy_net = NeuralNetwork(net_arch, input_dim)
        self.chromosome_length = len(dummy_net.get_weights_flat())
        self.population = [self._random_chromosome() for _ in range(pop_size)]

    def _random_chromosome(self):
        return np.random.normal(0, 0.01, self.chromosome_length)

    def _fitness(self, chromosome):
        net = NeuralNetwork(self.net_arch, self.input_dim)
        net.set_weights_flat(chromosome)
        mse = net.compute_mse(self.X_train, self.y_train)
        return 1 / (mse + 1e-8)  

    def _select(self, fitness_scores):
        total = sum(fitness_scores)
        probs = [f / total for f in fitness_scores]
        return self.population[np.random.choice(len(self.population), p=probs)]

    def _mutate(self, chromosome):
        mask = np.random.rand(len(chromosome)) < self.p #boolean values
        mutation = np.random.normal(0, self.K, len(chromosome)) * mask
        return chromosome + mutation

    def _crossover(self, parent1, parent2):
        return (parent1 + parent2) / 2

    def run(self):
        for generation in range(1, self.n_iter + 1):
            fitness_scores = [self._fitness(ch) for ch in self.population]
            sorted_indices = np.argsort(fitness_scores)[::-1]

            # Keep chromosomes and their fitness values in the same order.
            self.population = [self.population[i] for i in sorted_indices]
            fitness_scores = [fitness_scores[i] for i in sorted_indices]

            next_gen = self.population[:self.elitism]

            while len(next_gen) < self.pop_size:
                parent1 = self._select(fitness_scores)
                parent2 = self._select(fitness_scores)
                child = self._crossover(parent1, parent2)
                child = self._mutate(child)
                next_gen.append(child)

            self.population = next_gen

            if generation % 2000 == 0:
                # Children can outperform the elite, so evaluate the new generation
                # instead of assuming population[0] is still the best chromosome.
                generation_fitness = [self._fitness(ch) for ch in self.population]
                best_index = int(np.argmax(generation_fitness))
                best = self.population[best_index]
                net = NeuralNetwork(self.net_arch, self.input_dim)
                net.set_weights_flat(best)
                err = net.compute_mse(self.X_train, self.y_train)
                print(f"[Train error @{generation}]: {err:.6f}")

        final_fitness = [self._fitness(ch) for ch in self.population]
        best_index = int(np.argmax(final_fitness))
        return self.population[best_index]

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', required=True)
    parser.add_argument('--test', required=True)
    parser.add_argument('--nn', required=True, choices=['5s', '20s', '5s5s'])
    parser.add_argument('--popsize', type=int, required=True)
    parser.add_argument('--elitism', type=int, required=True)
    parser.add_argument('--p', type=float, required=True)
    parser.add_argument('--K', type=float, required=True)
    parser.add_argument('--iter', type=int, required=True)
    args = parser.parse_args()

    X_train, y_train = load_csv_dataset(args.train)
    X_test, y_test = load_csv_dataset(args.test)

    ga = GeneticAlgorithm(
        net_arch=args.nn,
        input_dim=X_train.shape[1],
        pop_size=args.popsize,
        elitism=args.elitism,
        mutation_p=args.p,
        mutation_K=args.K,
        n_iter=args.iter,
        X_train=X_train,
        y_train=y_train
    )
    best_chromosome = ga.run()

    best_net = NeuralNetwork(args.nn, X_train.shape[1])
    best_net.set_weights_flat(best_chromosome)
    test_err = best_net.compute_mse(X_test, y_test)
    print(f"[Test error]: {test_err:.6f}")