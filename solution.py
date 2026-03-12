import numpy as np
from sklearn.tree import DecisionTreeRegressor


class GBCustomRegressor:
    def __init__(
            self,
            *,
            learning_rate=0.1,
            n_estimators=100,
            criterion="friedman_mse",
            min_samples_split=2,
            min_samples_leaf=1,
            max_depth=3,
            random_state=None
    ):
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.random_state = random_state
        self.trees = []
        self.weights = []
        self.initial = None

    def fit(self, x, y):
        self.initial = np.mean(y)
        current_pred = np.full_like(y, self.initial)

        for _ in range(self.n_estimators):
            r_i = y - current_pred

            current_tree = DecisionTreeRegressor(
                criterion=self.criterion,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_depth=self.max_depth,
                random_state=self.random_state
            )
            current_tree.fit(x, r_i)
            tree_pred = current_tree.predict(x)

            gamma_denominator = np.sum(np.power(tree_pred, 2))
            if gamma_denominator == 0:
                gamma = 0
            else:
                gamma = np.sum(r_i * tree_pred) / gamma_denominator

            current_pred += gamma * self.learning_rate * tree_pred

            self.trees.append(current_tree)
            self.weights.append(gamma * self.learning_rate)

    def predict(self, x):
        y_pred = np.full(x.shape[0], self.initial)
        for tree, weight in zip(self.trees, self.weights):
            y_pred += weight * tree.predict(x)
        return y_pred

    @property
    def estimators_(self):
        return self.trees


class GBCustomClassifier:
    def __init__(
            self,
            *,
            learning_rate=0.1,
            n_estimators=100,
            criterion="friedman_mse",
            min_samples_split=2,
            min_samples_leaf=1,
            max_depth=3,
            random_state=None
    ):
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_depth = max_depth
        self.random_state = random_state
        self.trees = []
        self.weights = []
        self.initial = None

    def fit(self, x, y):
        self.initial = np.log(np.mean(y) / (1 - np.mean(y)))
        current_logit = np.full_like(y, self.initial, dtype=float)

        for _ in range(self.n_estimators):
            probs = 1 / (1 + np.exp(-current_logit))

            r_i = y - probs

            current_tree = DecisionTreeRegressor(
                criterion=self.criterion,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_depth=self.max_depth,
                random_state=self.random_state
            )
            current_tree.fit(x, r_i)
            tree_pred = current_tree.predict(x)

            denominator = np.sum(tree_pred * tree_pred)
            if denominator == 0:
                gamma = 0
            else:
                gamma = np.sum(r_i * tree_pred) / denominator

            current_logit += gamma * self.learning_rate * tree_pred

            self.trees.append(current_tree)
            self.weights.append(gamma * self.learning_rate)

    def predict_proba(self, x):
        logits = np.full(x.shape[0], self.initial)
        for tree, weight in zip(self.trees, self.weights):
            logits += weight * tree.predict(x)
        probs = 1 / (1 + np.exp(-logits))
        return np.vstack((1 - probs, probs)).T

    def predict(self, x):
        probs = self.predict_proba(x)[:, 1]
        return (probs >= 0.5).astype(int)

    @property
    def estimators_(self):
        return self.trees
