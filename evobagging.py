import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.utils import resample
from sklearn.metrics import accuracy_score

RND = 42

class EvoBaggingClassifier(BaseEstimator, ClassifierMixin):
    """
    EvoBagging classifier that uses a genetic algorithm to evolve 
    the bootstrap samples for the ensemble.
    """
    def __init__(self, base_estimator=None, n_bags=30, n_iter=50, 
                 crossover_rate=0.8, mutation_rate=0.2, tournament_size=3):
        self.base_estimator = base_estimator if base_estimator else DecisionTreeClassifier()
        self.n_bags = n_bags
        self.n_iter = n_iter
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.estimators_ = []
        self.bags_ = []

    def _get_fitness(self, bag, X, y):
        """Calculates the fitness of a single bag."""
        X_sample, y_sample = X[bag], y[bag]
        # Handle cases where a sample has only one class
        if len(np.unique(y_sample)) < 2:
            return 0.0
        
        # Simple fitness: accuracy of the base estimator on this bag
        # Always work on a fresh clone to avoid shared state
        model = clone(self.base_estimator)
        model.fit(X_sample, y_sample)
        predictions = model.predict(X_sample)
        return accuracy_score(y_sample, predictions)

    def _selection(self, population, fitnesses):
        """Tournament selection."""
        selected_indices = np.random.randint(0, len(population), self.tournament_size)
        best_contender_idx = max(selected_indices, key=lambda i: fitnesses[i])
        return population[best_contender_idx]

    def _crossover(self, parent1, parent2):
        """One-point crossover."""
        if np.random.rand() < self.crossover_rate:
            point = np.random.randint(1, len(parent1) - 1)
            child1 = np.concatenate((parent1[:point], parent2[point:]))
            child2 = np.concatenate((parent2[:point], parent1[point:]))
            return child1, child2
        return parent1, parent2

    def _mutation(self, bag, n_samples):
        """Random index replacement mutation."""
        if np.random.rand() < self.mutation_rate:
            mutation_point = np.random.randint(0, len(bag))
            new_gene = np.random.randint(0, n_samples)
            bag[mutation_point] = new_gene
        return bag

    def fit(self, X, y):
        """Fit the EvoBagging model."""
        n_samples = X.shape[0]
        
        # 1. Initialize population of bags
        population = [resample(np.arange(n_samples)) for _ in range(self.n_bags)]

        # 2. Evolutionary loop
        for _ in range(self.n_iter):
            # Calculate fitness for each bag
            fitnesses = [self._get_fitness(bag, X, y) for bag in population]

            new_population = []
            for _ in range(self.n_bags // 2):
                # Selection
                parent1 = self._selection(population, fitnesses)
                parent2 = self._selection(population, fitnesses)
                
                # Crossover
                child1, child2 = self._crossover(parent1, parent2)
                
                # Mutation
                child1 = self._mutation(child1, n_samples)
                child2 = self._mutation(child2, n_samples)
                
                new_population.extend([child1, child2])
            
            population = new_population

        self.bags_ = population
        # Expose classes_ for downstream consumers
        self.classes_ = np.array([0, 1])
        
        # 3. Train final estimators on the evolved bags
        self.estimators_ = []
        for bag in self.bags_:
            X_sample, y_sample = X[bag], y[bag]
            # Train an independent clone to avoid shared state across bags
            estimator = clone(self.base_estimator)
            estimator.fit(X_sample, y_sample)
            self.estimators_.append(estimator)
        return self

    def predict(self, X):
        """Make predictions."""
        # Aggregate predictions from all estimators (majority vote)
        predictions = np.array([est.predict(X) for est in self.estimators_])
        return np.apply_along_axis(lambda x: np.bincount(x).argmax(), axis=0, arr=predictions)

    def predict_proba(self, X):
        """Predict class probabilities."""
        # Average probabilities across independently trained estimators
        probas = []
        for est in self.estimators_:
            if hasattr(est, "predict_proba"):
                probas.append(est.predict_proba(X))
            else:
                # Fallback: derive pseudo-probas from predictions if needed
                preds = est.predict(X)
                # Map predictions to one-hot and average
                proba = np.vstack([1 - preds, preds]).T.astype(float)
                probas.append(proba)
        probas = np.array(probas)
        return np.mean(probas, axis=0)
